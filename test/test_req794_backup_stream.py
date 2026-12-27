"""Offline backup stream and legacy-format compatibility checks."""
import hashlib
import io
import os
import tarfile
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from services import backup_service


class BoundedFile:
    def __init__(self, file): self.file=file
    def tell(self): return self.file.tell()
    def seek(self, *args): return self.file.seek(*args)
    def seekable(self): return True
    def read(self, amount=-1):
        assert 0 < amount <= 1024*1024
        return self.file.read(amount)


def test_signed_upload_streams_exact_bytes_with_existing_signature(tmp_path, monkeypatch):
    fixed=datetime(2026,1,1,tzinfo=timezone.utc)
    monkeypatch.setattr(backup_service,'_utc_now',lambda:fixed)
    client=backup_service.CloudflareR2Client({'account_id':'fixture','access_key_id':'key',
                                               'secret_access_key':'secret','bucket':'bucket'})
    calls=[]
    class FakeSession:
        def __init__(self, **kwargs): self.options=kwargs.get('curl_options') or {}
        def __enter__(self): return self
        def __exit__(self,*_): pass
        def request(self, method, url, **kwargs):
            reader=self.options.get(backup_service.CurlOpt.READFUNCTION)
            if reader is None:
                data=kwargs['data']
            else:
                parts=[]
                while part:=reader(65536): parts.append(part)
                data=b''.join(parts)
                assert self.options[backup_service.CurlOpt.INFILESIZE_LARGE]==len(data)
                assert kwargs['allow_redirects'] is False
            calls.append((method,url,kwargs['headers'],data))
            return SimpleNamespace(status_code=200,headers={'etag':'"synthetic"'})
    client.session=FakeSession()
    monkeypatch.setattr(backup_service.requests,'Session',FakeSession)
    data=os.urandom(3*1024*1024+17)
    client.upload_bytes('path/item',data,content_type='application/octet-stream',metadata={'trigger':'test'})
    path=tmp_path/'synthetic.bin';path.write_bytes(data)
    with path.open('rb') as raw:
        result=client.upload_file('path/item',BoundedFile(raw),content_type='application/octet-stream',metadata={'trigger':'test'})
    assert result=={'key':'path/item','etag':'synthetic'}
    assert calls[0]==calls[1]
    assert calls[1][2]['x-amz-content-sha256']==hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize('encrypted',[False,True])
def test_backup_upload_stream_keeps_existing_archive_and_encryption_format(monkeypatch,encrypted):
    settings={'encrypt':encrypted,'passphrase':'synthetic-only','include':{},'rotation_keep':0}
    monkeypatch.setattr(backup_service.config,'get_backup_settings',lambda:settings)
    saved=[];clients=[]
    class FakeClient:
        prefix='backups'
        def __init__(self, _): self.closed=False;clients.append(self)
        def validate(self): pass
        def upload_file(self,key,payload,**kwargs):
            chunks=[]
            while chunk:=payload.read(32768): chunks.append(chunk)
            saved.append((key,b''.join(chunks),kwargs,payload))
            return {'key':key,'etag':'fixture'}
        def close(self): self.closed=True
    monkeypatch.setattr(backup_service,'CloudflareR2Client',FakeClient)
    service=backup_service.BackupService()
    monkeypatch.setattr(service,'_apply_rotation',lambda *_:None)
    result=service._run_backup_once(trigger='test')
    key,payload,_,file=saved[0]
    assert file.closed and clients[0].closed and result['size']==len(payload)
    assert key.endswith('.tar.gz.enc' if encrypted else '.tar.gz')
    decoded=backup_service._openssl_decrypt(payload,'synthetic-only') if encrypted else payload
    with tarfile.open(fileobj=io.BytesIO(decoded),mode='r:gz') as archive:
        assert archive.getmember('backup-metadata.json').size > 0


def test_upload_failure_closes_stream_and_skips_rotation(monkeypatch):
    monkeypatch.setattr(backup_service.config,'get_backup_settings',lambda:{'encrypt':False,'include':{}})
    clients=[];rotation=[]
    class FailedClient:
        prefix='backups'
        def __init__(self,_): self.closed=False;self.file=None;clients.append(self)
        def validate(self): pass
        def upload_file(self,key,payload,**kwargs): self.file=payload;raise backup_service.BackupError('synthetic failure')
        def close(self): self.closed=True
    monkeypatch.setattr(backup_service,'CloudflareR2Client',FailedClient)
    service=backup_service.BackupService()
    monkeypatch.setattr(service,'_apply_rotation',lambda *_:rotation.append(True))
    with pytest.raises(backup_service.BackupError,match='synthetic failure'):
        service._run_backup_once(trigger='test')
    assert clients[0].closed and clients[0].file.closed and not rotation


def test_r2_download_reads_chunks_and_closes_response_on_error(monkeypatch):
    client=backup_service.CloudflareR2Client({'account_id':'fixture','access_key_id':'key',
                                               'secret_access_key':'secret','bucket':'bucket'})
    responses=[]
    class FakeResponse:
        status_code=200
        def __init__(self, fail=False): self.fail=fail;self.closed=False;responses.append(self)
        @property
        def content(self): raise AssertionError('must not buffer response')
        def iter_content(self, chunk_size=None):
            assert chunk_size is None
            yield b'first'
            if self.fail: raise OSError('synthetic interrupted download')
            yield b'second'
        def close(self): self.closed=True
    monkeypatch.setattr(client,'_request',lambda *args,**kwargs:FakeResponse())
    output=io.BytesIO();client.download_file('key',output)
    assert output.getvalue()==b'firstsecond' and responses[-1].closed
    monkeypatch.setattr(client,'_request',lambda *args,**kwargs:FakeResponse(fail=True))
    with pytest.raises(OSError,match='interrupted download'):
        client.download_file('key',io.BytesIO())
    assert responses[-1].closed


@pytest.mark.parametrize('encrypted',[False,True])
def test_download_stream_matches_legacy_bytes_and_decryption(monkeypatch,encrypted):
    data=os.urandom(2*1024*1024+17)
    remote=backup_service._openssl_encrypt(data,'synthetic-only') if encrypted else data
    monkeypatch.setattr(backup_service.config,'get_backup_settings',lambda:{'passphrase':'synthetic-only'})
    clients=[]
    class FakeClient:
        def __init__(self,_): self.closed=False;clients.append(self)
        def download_bytes(self,key): return remote
        def download_file(self,key,destination):
            for offset in range(0,len(remote),32768): destination.write(remote[offset:offset+32768])
        def close(self): self.closed=True
    monkeypatch.setattr(backup_service,'CloudflareR2Client',FakeClient)
    service=backup_service.BackupService()
    key='backups/test.tar.gz.enc' if encrypted else 'backups/test.tar.gz'
    legacy=service.download_backup(key)
    streamed=service.download_backup_file(key)
    try:
        assert (streamed['name'],streamed['size'],streamed['content_type']) == (legacy['name'],legacy['size'],legacy['content_type'])
        assert streamed['payload'].read()==legacy['payload']==data
        assert all(client.closed for client in clients)
    finally:
        streamed['payload'].close()


def test_download_decryption_failure_closes_temporary_files(monkeypatch):
    monkeypatch.setattr(backup_service.config,'get_backup_settings',lambda:{'passphrase':'synthetic-only'})
    clients=[]
    class FakeClient:
        def __init__(self,_): self.closed=False;self.file=None;clients.append(self)
        def download_file(self,key,destination): self.file=destination;destination.write(b'invalid ciphertext')
        def close(self): self.closed=True
    monkeypatch.setattr(backup_service,'CloudflareR2Client',FakeClient)
    with pytest.raises(backup_service.BackupError):
        backup_service.BackupService().download_backup_file('backups/test.tar.gz.enc')
    assert clients[0].closed and clients[0].file.closed


def test_http_download_keeps_headers_and_closes_stream(monkeypatch):
    import tempfile
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api import system
    payload=tempfile.TemporaryFile();data=b'synthetic-backup'*10000;payload.write(data);payload.seek(0)
    monkeypatch.setattr(system,'require_admin',lambda _:None)
    monkeypatch.setattr(system.backup_service,'download_backup_file',lambda _: {
        'name':'backup.tar.gz','size':len(data),'content_type':'application/gzip','payload':payload})
    app=FastAPI();app.include_router(system.create_router('test'))
    with TestClient(app) as client:
        response=client.get('/api/backups/download',params={'key':'synthetic'})
    assert response.status_code==200 and response.content==data
    assert response.headers['content-length']==str(len(data))
    assert 'backup.tar.gz' in response.headers['content-disposition']
    assert payload.closed


def test_http_download_stream_failure_closes_temporary_file(monkeypatch):
    import tempfile
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api import system
    raw=tempfile.TemporaryFile();raw.write(b'synthetic');raw.seek(0)
    class FailedPayload:
        def __init__(self): self.sent=False
        def read(self,amount):
            if self.sent: raise OSError('synthetic stream interruption')
            self.sent=True
            return raw.read(amount)
        def close(self): raw.close()
    payload=FailedPayload()
    monkeypatch.setattr(system,'require_admin',lambda _:None)
    monkeypatch.setattr(system.backup_service,'download_backup_file',lambda _: {
        'name':'backup.tar.gz','size':9,'content_type':'application/gzip','payload':payload})
    app=FastAPI();app.include_router(system.create_router('test'))
    with pytest.raises(Exception):
        with TestClient(app) as client:
            client.get('/api/backups/download',params={'key':'synthetic'})
    assert raw.closed


@pytest.mark.skipif(os.name != "posix", reason="Unix socket is unavailable")
def test_libcurl_upload_stream_over_isolated_unix_socket(tmp_path, monkeypatch):
    import socket
    import tempfile
    import threading
    from curl_cffi import requests as curl_requests
    fd,address=tempfile.mkstemp(prefix='r794sock-',dir='/tmp')
    os.close(fd);os.unlink(address)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    server.bind(address);server.listen(1);server.settimeout(10)
    data=os.urandom(512*1024+19);received=[];errors=[]
    def serve():
        try:
            connection,_=server.accept()
            with connection:
                connection.settimeout(10);incoming=b''
                while b'\r\n\r\n' not in incoming: incoming+=connection.recv(65536)
                headers,body=incoming.split(b'\r\n\r\n',1)
                if b'expect: 100-continue' in headers.lower():
                    connection.sendall(b'HTTP/1.1 100 Continue\r\n\r\n')
                while len(body)<len(data):
                    chunk=connection.recv(65536)
                    if not chunk: break
                    body+=chunk
                received.append((headers,body))
                connection.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: "fixture"\r\n\r\n')
        except Exception as exc: errors.append(exc)
    thread=threading.Thread(target=serve);thread.start()
    class LocalClient(backup_service.CloudflareR2Client):
        @property
        def endpoint(self): return 'http://localhost'
    client=LocalClient({'account_id':'fixture','access_key_id':'key','secret_access_key':'secret','bucket':'bucket'})
    original=curl_requests.Session
    def local_session(**kwargs):
        kwargs.setdefault('curl_options',{})[backup_service.CurlOpt.UNIX_SOCKET_PATH]=address
        return original(**kwargs)
    monkeypatch.setattr(backup_service.requests,'Session',local_session)
    path=tmp_path/'input.bin';path.write_bytes(data)
    try:
        with path.open('rb') as payload:
            result=client.upload_file('test',payload,content_type='application/octet-stream')
        thread.join(10)
        assert not thread.is_alive() and not errors
        assert result['etag']=='fixture' and received[0][1]==data
        assert hashlib.sha256(data).hexdigest().encode() in received[0][0]
        assert f'content-length: {len(data)}'.encode() in received[0][0].lower()
    finally:
        client.close();server.close();thread.join(10)
        if os.path.exists(address): os.unlink(address)


def test_signed_upload_read_failure_never_reports_success(tmp_path, monkeypatch):
    client=backup_service.CloudflareR2Client({'account_id':'fixture','access_key_id':'key',
                                               'secret_access_key':'secret','bucket':'bucket'})
    class FakeSession:
        def __init__(self,**kwargs): self.reader=kwargs['curl_options'][backup_service.CurlOpt.READFUNCTION]
        def __enter__(self): return self
        def __exit__(self,*_): pass
        def request(self,*args,**kwargs):
            assert self.reader(1024)==0x10000000
            return SimpleNamespace(status_code=200,headers={})
    monkeypatch.setattr(backup_service.requests,'Session',FakeSession)
    path=tmp_path/'synthetic';path.write_bytes(b'payload')
    class FailDuringSend(BoundedFile):
        def __init__(self,file): super().__init__(file);self.hash_done=False
        def seek(self,*args):
            result=super().seek(*args)
            if args==(0,): self.hash_done=True
            return result
        def read(self,amount=-1):
            if self.hash_done: raise OSError('synthetic read failure')
            return super().read(amount)
    with path.open('rb') as raw, pytest.raises(backup_service.BackupError,match='上传流'):
        client.upload_file('item',FailDuringSend(raw),content_type='application/octet-stream')
    client.close()


@pytest.mark.skipif(os.name != 'posix', reason='Unix socket is unavailable')
def test_libcurl_download_stream_over_isolated_unix_socket(tmp_path, monkeypatch):
    import socket
    import tempfile
    import threading
    from curl_cffi import requests as curl_requests
    fd,address=tempfile.mkstemp(prefix='r794sock-',dir='/tmp')
    os.close(fd);os.unlink(address)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    server.bind(address);server.listen(1);server.settimeout(10)
    data=os.urandom(512*1024+19);errors=[]
    def serve():
        try:
            connection,_=server.accept()
            with connection:
                connection.settimeout(10);incoming=b''
                while b'\r\n\r\n' not in incoming: incoming+=connection.recv(65536)
                connection.sendall(f'HTTP/1.1 200 OK\r\nContent-Length: {len(data)}\r\n\r\n'.encode())
                for offset in range(0,len(data),32768): connection.sendall(data[offset:offset+32768])
        except Exception as exc: errors.append(exc)
    thread=threading.Thread(target=serve);thread.start()
    original=curl_requests.Session
    def local_session(**kwargs):
        kwargs.setdefault('curl_options',{})[backup_service.CurlOpt.UNIX_SOCKET_PATH]=address
        return original(**kwargs)
    monkeypatch.setattr(backup_service.requests,'Session',local_session)
    class LocalClient(backup_service.CloudflareR2Client):
        @property
        def endpoint(self): return 'http://localhost'
    client=LocalClient({'account_id':'fixture','access_key_id':'key','secret_access_key':'secret','bucket':'bucket'})
    try:
        with tempfile.TemporaryFile() as output:
            client.download_file('test',output);output.seek(0)
            assert output.read()==data
        thread.join(10)
        assert not thread.is_alive() and not errors
    finally:
        client.close();server.close();thread.join(10)
        if os.path.exists(address): os.unlink(address)


def test_download_client_close_failure_does_not_leak_tempfile(monkeypatch):
    monkeypatch.setattr(backup_service.config,'get_backup_settings',lambda:{})
    clients=[]
    class BadClose:
        def __init__(self,_): self.file=None;clients.append(self)
        def download_file(self,key,destination): self.file=destination;destination.write(b'data')
        def close(self): raise OSError('synthetic close failure')
    monkeypatch.setattr(backup_service,'CloudflareR2Client',BadClose)
    with pytest.raises(OSError,match='synthetic close failure'):
        backup_service.BackupService().download_backup_file('backups/test.tar.gz')
    assert clients[0].file.closed


@pytest.mark.parametrize('encrypted',[False,True])
def test_backup_detail_stream_matches_legacy_archive_details(monkeypatch,encrypted):
    raw=os.urandom(3*1024*1024+11)
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz') as tar:
        for name,contents in [('backup-metadata.json',b'{"trigger":"synthetic"}'),
                              ('snapshots/accounts.json',b'[{"id":1},{"id":2}]'),
                              ('data/big.bin',raw)]:
            item=tarfile.TarInfo(name);item.size=len(contents);tar.addfile(item,io.BytesIO(contents))
    archive=buffer.getvalue()
    remote=backup_service._openssl_encrypt(archive,'synthetic-only') if encrypted else archive
    monkeypatch.setattr(backup_service.config,'get_backup_settings',lambda:{'passphrase':'synthetic-only'})
    class FakeClient:
        def __init__(self,_): pass
        def download_file(self,key,destination):
            for offset in range(0,len(remote),32768): destination.write(remote[offset:offset+32768])
        def close(self): pass
    monkeypatch.setattr(backup_service,'CloudflareR2Client',FakeClient)
    service=backup_service.BackupService()
    key='backups/test.tar.gz.enc' if encrypted else 'backups/test.tar.gz'
    expected=service._decode_archive_detail(archive)
    result=service.get_backup_detail(key)
    assert {k:result[k] for k in expected}==expected
    assert result['files'][0]['sha256']==hashlib.sha256(raw).hexdigest()
    assert result['files'][0]['size']==len(raw)
