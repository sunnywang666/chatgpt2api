import sys
import unittest
from dataclasses import replace
from pathlib import Path
from services.admission_planner import *


def request(n=0, source='happy', owner=None, account=None, group=None, fair_group=None, product_lane=None,
            state='queued', operation='image', route='chat', model='fixture-model'):
    return WaitingRequest(RequestRef(owner or source, operation, f'request-{n}'), source, n, route, model, operation,
                          True, state=state, bound_account=account, order_group=group,
                          fair_group=fair_group,
                          product_lane=product_lane,
                          needs=(Need('workers'),))


def fixture(accounts=1, per_account=4, requests=None, now=100., interval=10.):
    # Numbers are engineering fixtures, NOT production recommendations.
    resources = [Resource('workers', 100, 0, 0)]
    offers = []
    for i in range(accounts):
        identity = f'account-{i}'
        resources += [Resource(f'{identity}:turn', 1, 0, 0, interval),
                      Resource(f'{identity}:image', per_account, 0, 0)]
        offers += [Offer(identity, 'chat', 'fixture-model', 'image',
                         (Need(f'{identity}:turn'), Need(f'{identity}:image'))),
                   Offer(identity, 'chat', 'fixture-model', 'text', (Need(f'{identity}:turn'),))]
    return Snapshot('revision-0', now, now + 10000, tuple(resources), tuple(offers), tuple(requests or [request()]))


def resource_update(snapshot, key, **changes):
    return replace(snapshot, resources=tuple(replace(r, **changes) if r.key == key else r for r in snapshot.resources),
                   revision=snapshot.revision + '+change')


def apply_in_fixture(snapshot, dispatch, *, finish_turn=False):
    """Test-only store projection; NOT the production atomic adapter.

    The actual Provider adapter must reserve original receipts and occupancy in
    one transaction. Clock updates here simulate the sending edge, not a
    pre-write into the existing account pacer. The tests below make no claim of
    that production integration.
    """
    if snapshot.revision != dispatch.expected_revision:
        raise ValueError('stale reservation')
    requirements = {n.resource: n.units for n in dispatch.needs}
    deadlines = dict(dispatch.pacing_preview)
    resources = []
    for resource in snapshot.resources:
        updated = resource
        if resource.key in requirements:
            updated = replace(updated, occupied=resource.occupied + requirements[resource.key],
                              next_at=deadlines.get(resource.key, resource.next_at))
        if finish_turn and (resource.key.endswith(':turn') or resource.key == 'workers'):
            updated = replace(updated, occupied=resource.occupied)
        resources.append(updated)
    rows = tuple(replace(r, state='active', bound_account=dispatch.account) if r.ref == dispatch.ref else r for r in snapshot.requests)
    selected = next(row for row in snapshot.requests if row.ref == dispatch.ref)
    groups = dict(snapshot.last_group_by_source)
    groups[dispatch.source] = fairness_lane(selected.fair_group)
    return replace(snapshot, resources=tuple(resources), requests=rows, revision=snapshot.revision + '+reserved',
                   last_source=dispatch.source, last_account=dispatch.account,
                   last_group_by_source=tuple(groups.items()))


class PlannerTests(unittest.TestCase):
    def test_identifier_limits_apply_to_every_character_of_a_resource(self):
        for c in range(32):
            with self.subTest(c=c), self.assertRaises(InvalidSnapshot):
                Need('账号 ' + chr(c) + ' 末')
        name = '账号 \x7f' + '图' * 296
        self.assertEqual(Need(name).resource, name)
        for invalid in (None, '', name + 'x'):
            with self.assertRaises(InvalidSnapshot):
                Need(invalid)

    def test_ready_item_is_selected(self):
        self.assertEqual(choose_next(fixture(),100).dispatch.account, 'account-0')

    def test_invalid_send_count_keeps_order_barrier_without_consuming_capacity(self):
        first = replace(request(1, group="one"), send_count_valid=False)
        following = request(2, group="one")
        independent = request(3, group="two")
        result = choose_next(fixture(requests=[first, following, independent]), 100)
        self.assertEqual(result.dispatch.ref, independent.ref)
        blocked = {r.ref: r for r in result.deferred}
        self.assertEqual(blocked[first.ref].reasons, ("invalid_send_count",))
        self.assertIsNone(blocked[first.ref].next_at)
        self.assertIn("earlier_group_request_unfinished", blocked[following.ref].reasons)
        with self.assertRaises(InvalidSnapshot):
            replace(first, send_count_valid=1)

    def test_trusted_product_lane_keeps_fresh_products_in_the_last_phase(self):
        image = request(1, source='listing', fair_group='product-continuation:image', product_lane='continuation')
        fresh = request(2, source='listing', fair_group='product-new', product_lane='new')
        ordinary = request(3, source='listing', fair_group=None)
        snap = replace(fixture(requests=[fresh, image]),
                       last_group_by_source=(('listing', 'workflow:product-new'),))
        # A cursor toward fresh work cannot jump its last phase ahead of a
        # trusted image continuation.
        self.assertEqual(choose_next(snap, 100).dispatch.ref, image.ref)
        after_continuation = replace(snap, requests=(image, ordinary), last_source='listing',
                                    last_group_by_source=(('listing', 'workflow:product-continuation:image'),))
        # Non-product traffic remains in the same primary fair phase.
        self.assertEqual(choose_next(after_continuation, 100).dispatch.ref, ordinary.ref)

    def test_no_fixed_global_four_cap(self):
        jobs = [request(i) for i in range(30)]
        snap = fixture(4, requests=jobs, interval=1)
        now = 100
        selected = []
        for _ in range(16):
            d = choose_next(snap, now).dispatch
            self.assertIsNotNone(d)
            selected.append(d)
            snap = apply_in_fixture(snap, d, finish_turn=True)
            now += 1
        self.assertIsNone(choose_next(snap, now).dispatch)
        new = fixture(5, requests=jobs)
        additional_resources = tuple(r for r in new.resources if r.key.startswith('account-4:'))
        additional_offers = tuple(o for o in new.offers if o.account == 'account-4')
        snap = replace(snap, resources=snap.resources+additional_resources, offers=snap.offers+additional_offers,
                       revision='fifth-account-ready')
        for _ in range(4):
            d = choose_next(snap, now).dispatch
            self.assertEqual(d.account, 'account-4')
            selected.append(d)
            snap = apply_in_fixture(snap, d, finish_turn=True)
            now += 10
        self.assertEqual(len({d.ref for d in selected}),20)
        self.assertIsNone(choose_next(snap,now).dispatch)

    def test_duplicate_account_offer_does_not_add_capacity(self):
        snap = fixture()
        snap = replace(snap,offers=snap.offers*2,resources=snap.resources*2)
        snap = resource_update(snap,'account-0:image',occupied=4)
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_conflicting_duplicate_is_rejected(self):
        snap = fixture()
        with self.assertRaises(InvalidSnapshot):
            choose_next(replace(snap,resources=snap.resources+(Resource('workers',5,0,0),)),100)

    def test_disabled_offer_adds_no_usable_capacity(self):
        snap = fixture()
        snap = replace(snap,offers=tuple(replace(o,enabled=False) for o in snap.offers))
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_disabled_offer_diagnostics_do_not_evaluate_new_combined_needs(self):
        snap = fixture(requests=[replace(request(), needs=(Need('account-0:turn'),))])
        snap = replace(snap, offers=tuple(replace(offer, enabled=False) for offer in snap.offers))

        out = choose_next(snap, 100)

        self.assertIsNone(out.dispatch)
        self.assertEqual(out.deferred[0].reasons, ('no_matching_account',))

    def test_offer_preference_and_rotation_keep_dispatch_order(self):
        snap = fixture(2, interval=0)
        preferred = tuple(replace(offer, preference=1 if offer.account == 'account-0' else 0)
                          for offer in snap.offers)

        self.assertEqual(choose_next(replace(snap, offers=preferred), 100).dispatch.account, 'account-1')
        self.assertEqual(choose_next(replace(snap, last_account='account-0'), 100).dispatch.account, 'account-1')

    def test_missing_bound_offer_diagnostic_does_not_infer_account_failure(self):
        snap = fixture(requests=[request(account='absent-account')])

        out = choose_next(snap, 100)

        self.assertIsNone(out.dispatch)
        self.assertIsNone(out.next_wake_at)
        self.assertEqual(out.deferred[0].reasons, ('bound_account_unavailable',))
        self.assertEqual(out.deferred[0].offer_diagnostics, (
            OfferDiagnostic('absent-account', ('matching_offer_missing',)),))

    def test_restore_account_wakes_same_request(self):
        snap = fixture()
        disabled = replace(snap,offers=tuple(replace(o,enabled=False) for o in snap.offers))
        self.assertIsNone(choose_next(disabled,100).dispatch)
        self.assertEqual(choose_next(snap,100).dispatch.ref, snap.requests[0].ref)

    def test_unknown_usage_cannot_be_invented_as_zero(self):
        snap = resource_update(fixture(),'account-0:image',occupied=None)
        out = choose_next(snap,100)
        self.assertIsNone(out.dispatch)
        self.assertIn('occupancy_unknown',out.deferred[0].reasons)

    def test_deferred_keeps_per_offer_resource_evidence(self):
        snap = fixture(2)
        snap = resource_update(snap, 'account-0:image', occupied=4)
        snap = resource_update(snap, 'account-1:turn', next_at=130)

        out = choose_next(snap, 100)

        self.assertIsNone(out.dispatch)
        self.assertEqual(out.next_wake_at, 130)
        diagnostics = {item.account: item for item in out.deferred[0].offer_diagnostics}
        full = next(block for block in diagnostics['account-0'].resource_blocks
                    if block.resource == 'account-0:image')
        paced = next(block for block in diagnostics['account-1'].resource_blocks
                     if block.resource == 'account-1:turn')
        self.assertEqual((full.capacity, full.occupied, full.required_units, full.next_at), (4, 4, 1, 0))
        self.assertEqual(full.blockers, ('resource_full',))
        self.assertEqual((paced.capacity, paced.occupied, paced.required_units, paced.next_at), (1, 0, 1, 130))
        self.assertEqual(paced.blockers, ('account_or_shared_pacing',))

    def test_unknown_occupancy_diagnostic_remains_unknown(self):
        snap = resource_update(fixture(), 'account-0:image', occupied=None)

        out = choose_next(snap, 100)

        image = next(block for block in out.deferred[0].offer_diagnostics[0].resource_blocks
                     if block.resource == 'account-0:image')
        self.assertIsNone(image.occupied)
        self.assertEqual(image.blockers, ('occupancy_unknown',))

    def test_shrink_under_active_occupancy_does_not_dispatch(self):
        snap = resource_update(fixture(),'account-0:image',capacity=1,occupied=3)
        self.assertIsNone(choose_next(snap,100).dispatch)
        self.assertEqual(next(r.occupied for r in snap.resources if r.key.endswith(':image')),3)

    def test_known_full_account_does_not_block_another_account(self):
        snap = resource_update(fixture(2),'account-0:image',occupied=4)
        self.assertEqual(choose_next(snap,100).dispatch.account,'account-1')

    def test_binding_cannot_move_to_free_account(self):
        snap = resource_update(fixture(2,requests=[request(account='account-0')]),'account-0:image',occupied=4)
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_future_start_gates_even_with_free_image_slots(self):
        snap = resource_update(fixture(),'account-0:turn',next_at=130)
        result = choose_next(snap,100)
        self.assertIsNone(result.dispatch)
        self.assertEqual(result.next_wake_at,130)
        self.assertIsNotNone(choose_next(snap,130).dispatch)

    def test_cooldown_does_not_take_worker(self):
        snap = resource_update(fixture(),'account-0:turn',next_at=300)
        result = choose_next(snap,100)
        self.assertIsNone(result.dispatch)
        self.assertEqual(snap.resources[0].occupied,0)

    def test_wait_is_max_of_constraints_min_of_accounts(self):
        snap = fixture(2)
        snap = resource_update(snap,'workers',next_at=120)
        snap = resource_update(snap,'account-0:turn',next_at=140)
        snap = resource_update(snap,'account-1:turn',next_at=130)
        self.assertEqual(choose_next(snap,100).next_wake_at,130)

    def test_unknown_ready_time_does_not_loop(self):
        snap = resource_update(fixture(),'account-0:turn',next_at=None)
        out = choose_next(snap,100)
        self.assertIsNone(out.dispatch)
        self.assertIsNone(out.next_wake_at)

    def test_fair_sources_round_robin(self):
        snap = fixture(3, requests=[request(i,s) for i in range(4) for s in ['happy','wb','ozon']],interval=0)
        sources=[]
        for _ in range(9):
            out=choose_next(snap,100)
            sources.append(out.dispatch.source)
            snap=apply_in_fixture(snap,out.dispatch,finish_turn=True)
        self.assertEqual(sources,['happy','ozon','wb']*3)

    def test_scheduled_workflows_round_robin_within_one_source(self):
        snap = fixture(2, requests=[
            request(0, source='user:one', fair_group='workflow-a'),
            request(1, source='user:one', fair_group='workflow-a'),
            request(2, source='user:one', fair_group='workflow-b'),
        ], interval=0)
        selected = []
        for _ in range(3):
            dispatch = choose_next(snap, 100).dispatch
            selected.append(dispatch.ref.request_id)
            snap = apply_in_fixture(snap, dispatch, finish_turn=True)
        self.assertEqual(selected, ['request-0', 'request-2', 'request-1'])

    def test_workflow_groups_do_not_expand_source_turns(self):
        snap = fixture(requests=[
            request(0, source='user:one', fair_group='workflow-a'),
            request(1, source='user:one', fair_group='workflow-b'),
            request(2, source='user:two', fair_group='workflow-a'),
            request(3, source='user:two', fair_group='workflow-b'),
        ], interval=0)
        selected = []
        for _ in range(4):
            dispatch = choose_next(snap, 100).dispatch
            selected.append(dispatch.source)
            snap = apply_in_fixture(snap, dispatch, finish_turn=True)
        self.assertEqual(selected, ['user:one', 'user:two', 'user:one', 'user:two'])

    def test_legacy_and_workflows_share_one_rotating_source_lane(self):
        snap = fixture(2, requests=[
            request(0, source='user:one'),
            request(1, source='user:one', fair_group='workflow-a'),
            request(2, source='user:one', fair_group='workflow-b'),
            request(3, source='user:two'),
            request(4, source='user:two', fair_group='workflow-a'),
            request(5, source='user:two', fair_group='workflow-b'),
        ], interval=0)
        selected = []
        for _ in range(6):
            dispatch = choose_next(snap, 100).dispatch
            selected.append((dispatch.source, dispatch.ref.request_id))
            snap = apply_in_fixture(snap, dispatch, finish_turn=True)
        self.assertEqual(selected, [
            ('user:one', 'request-0'), ('user:two', 'request-3'),
            ('user:one', 'request-1'), ('user:two', 'request-4'),
            ('user:one', 'request-2'), ('user:two', 'request-5'),
        ])

    def test_workflow_rotation_is_scoped_to_user_not_key_owner(self):
        snap = fixture(2, requests=[
            request(0, source='user:one', owner='key-a', fair_group='workflow-a'),
            request(1, source='user:one', owner='key-a', fair_group='workflow-a'),
            request(2, source='user:one', owner='key-b', fair_group='workflow-b'),
            request(3, source='user:two', owner='key-c', fair_group='workflow-a'),
            request(4, source='user:two', owner='key-c', fair_group='workflow-b'),
        ], interval=0)
        selected = []
        for _ in range(5):
            dispatch = choose_next(snap, 100).dispatch
            selected.append((dispatch.source, dispatch.ref.owner, dispatch.ref.request_id))
            snap = apply_in_fixture(snap, dispatch, finish_turn=True)
        self.assertEqual(selected, [
            ('user:one', 'key-a', 'request-0'),
            ('user:two', 'key-c', 'request-3'),
            ('user:one', 'key-b', 'request-2'),
            ('user:two', 'key-c', 'request-4'),
            ('user:one', 'key-a', 'request-1'),
        ])

    def test_unavailable_workflow_group_does_not_block_ready_group(self):
        snap = fixture(2, requests=[
            request(0, source='user:one', account='account-0', fair_group='workflow-a'),
            request(1, source='user:one', account='account-1', fair_group='workflow-b'),
        ])
        snap = resource_update(snap, 'account-0:turn', next_at=200)
        self.assertEqual(choose_next(snap, 100).dispatch.ref.request_id, 'request-1')

    def test_missing_old_cursor_does_not_reset_to_first(self):
        snap=replace(fixture(2,requests=[request(1,'happy'),request(2,'wb')]),last_source='ozon')
        self.assertEqual(choose_next(snap,100).dispatch.source,'wb')

    def test_busy_source_does_not_block_others(self):
        snap=fixture(2,requests=[request(0,'happy',account='account-0'),request(1,'wb',account='account-1')])
        snap=resource_update(snap,'account-0:turn',next_at=200)
        self.assertEqual(choose_next(snap,100).dispatch.source,'wb')

    def test_turn_resource_shared_between_text_and_images(self):
        snap=fixture(requests=[request(0,operation='text'),request(1,operation='image')],interval=0)
        dispatch=choose_next(snap,100).dispatch
        snap=apply_in_fixture(snap,dispatch)
        self.assertIsNone(choose_next(snap,100).dispatch)
        self.assertEqual(next(r.occupied for r in snap.resources if r.key.endswith(':image')),0)

    def test_image_slots_are_not_text_slots(self):
        snap=fixture(requests=[request(operation='text')])
        snap=resource_update(snap,'account-0:image',occupied=4)
        self.assertIsNotNone(choose_next(snap,100).dispatch)

    def test_saved_input_is_required_before_admission(self):
        snap=fixture(requests=[replace(request(),payload_saved=False)])
        self.assertIn('input_not_durable',choose_next(snap,100).deferred[0].reasons)

    def test_sent_unknown_and_terminal_are_never_replayed(self):
        snap=fixture(requests=[request(i,state=s) for i,s in enumerate(['active','unknown','failed','succeeded','cancelled'])])
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_unknown_previous_turn_preserves_group_order(self):
        snap=fixture(requests=[request(0,group='session-1',state='unknown'),request(1,group='session-1')])
        self.assertIn('earlier_group_request_unfinished',choose_next(snap,100).deferred[0].reasons)

    def test_other_group_can_progress(self):
        snap=fixture(requests=[request(0,group='one',state='active'),request(1,group='one'),request(2,group='two')])
        self.assertEqual(choose_next(snap,100).dispatch.ref.request_id,'request-2')

    def test_terminal_previous_turn_does_not_permanently_hold_session(self):
        snap=fixture(requests=[request(0,group='one',state='succeeded'),request(1,group='one')])
        self.assertEqual(choose_next(snap,100).dispatch.ref.request_id,'request-1')

    def test_other_owner_same_group_name_is_independent(self):
        snap=fixture(requests=[request(0,'a',group='one',state='unknown'),request(1,'b',group='one')])
        self.assertEqual(choose_next(snap,100).dispatch.source,'b')

    def test_chat_only_offer_does_not_substitute_codex(self):
        snap=fixture(requests=[request(route='codex')])
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_no_model_alias_guess(self):
        snap=fixture(requests=[request(model='new-unverified-model')])
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_global_server_limit_is_not_ignored(self):
        snap=resource_update(fixture(20),'workers',occupied=100)
        self.assertIsNone(choose_next(snap,100).dispatch)

    def test_future_and_expired_snapshot_are_not_dispatchable(self):
        for now in [99,10100,10101]:
            self.assertEqual(choose_next(fixture(),now).snapshot_problem,'snapshot_stale_or_future')

    def test_reservation_carries_expected_revision_and_clock(self):
        d=choose_next(fixture(),100).dispatch
        self.assertEqual(d.expected_revision,'revision-0')
        self.assertIn(('account-0:turn',110),d.pacing_preview)

    def test_stale_test_store_commit_rejected(self):
        snap=fixture(requests=[request(0),request(1)])
        first=choose_next(snap,100).dispatch
        second=choose_next(snap,100).dispatch
        after=apply_in_fixture(snap,first)
        with self.assertRaises(ValueError): apply_in_fixture(after,second)

    def test_no_input_mutation(self):
        snap=fixture()
        before=repr(snap)
        choose_next(snap,100)
        self.assertEqual(repr(snap),before)

    def test_duplicate_request_is_one_candidate(self):
        snap=fixture(requests=[request(),request()])
        d=choose_next(snap,100).dispatch
        self.assertEqual(d.ref,request().ref)

    def test_conflicting_request_identity_rejected(self):
        snap=fixture(requests=[request(),replace(request(),model='different')])
        with self.assertRaises(InvalidSnapshot): choose_next(snap,100)

    def test_invalid_numbers_rejected(self):
        for bad in [True,-1,float('inf'),float('nan')]:
            with self.assertRaises(InvalidSnapshot): Resource('slot',bad,0,0)

    def test_oversized_values_fail_closed(self):
        with self.assertRaises(InvalidSnapshot): Resource('slot',10**400,0,0)
        with self.assertRaises(InvalidSnapshot): Resource('slot',1,0,10**400)

    def test_absent_or_duplicate_resource_demand_rejected(self):
        snap=fixture()
        bad=replace(snap.offers[0],needs=(Need('missing'),))
        with self.assertRaises(InvalidSnapshot): choose_next(replace(snap,offers=(bad,)),100)
        with self.assertRaises(InvalidSnapshot): Offer('a','chat','m','image',(Need('x'),Need('x')))

    def test_new_account_does_not_release_unknown_occupancy(self):
        snap=fixture(2,requests=[request(0,state='unknown',account='account-0'),request(1)])
        snap=resource_update(snap,'account-0:image',occupied=4)
        out=choose_next(snap,100)
        self.assertEqual(out.dispatch.account,'account-1')
        self.assertEqual(snap.requests[0].state,'unknown')

class ProductPriorityTests(unittest.TestCase):
    def test_only_reorder_competitors_for_the_same_account(self):
        def step(i, account, current=False, op="text"):
            return replace(request(i, source="listing", account=account, product_lane="program", operation=op),
                           current_product=current)
        older = step(2, "account-0")
        current = step(3, "account-0", True, "image")
        peer = step(1, "account-1")
        snap = fixture(2, requests=[older, current, peer])
        self.assertEqual(choose_next(snap, 100).dispatch.ref, peer.ref)
        snap = replace(snap, requests=(older, current))
        self.assertEqual(choose_next(snap, 100).dispatch.ref, current.ref)
        # An image-only wait must leave the same account free for text.
        no_images = resource_update(snap, "account-0:image", capacity=0)
        choice = choose_next(no_images, 100)
        self.assertEqual(choice.dispatch.ref, older.ref)
        self.assertEqual([item.ref for item in choice.deferred], [current.ref])
        # With several physical places, keep the established rotation among peers.
        both = replace(snap, requests=(replace(older, current_product=True), current))
        self.assertEqual(choose_next(both, 100).dispatch.ref, older.ref)

    def test_first_program_turn_yields_to_real_handoff_on_this_account_only(self):
        first = request(1, source="listing", product_lane="program_start", operation="text")
        snap = fixture(2, per_account=1, requests=[first], interval=0)
        snap = replace(snap, offers=tuple(replace(offer, fresh_after=110.)
                                           if offer.account == "account-0" else offer
                                           for offer in snap.offers))
        self.assertEqual(choose_next(snap, 100).dispatch.account, "account-1")
        bound = replace(snap, requests=(replace(first, bound_account="account-0"),))
        waiting = choose_next(bound, 100)
        self.assertIsNone(waiting.dispatch)
        self.assertEqual(waiting.next_wake_at, 110.)
        self.assertEqual(choose_next(bound, 110).dispatch.account, "account-0")

    def test_older_fresh_waits_for_each_ready_continuation(self):
        fresh = request(1, source='listing', fair_group='product-new', product_lane='new')
        for sequence in range(2, 102):
            cont = request(sequence, source='listing', fair_group='product-continuation', product_lane='continuation')
            snap = fixture(requests=[fresh, cont], interval=0)
            self.assertEqual(choose_next(snap, 100).dispatch.ref, cont.ref, sequence)

    def test_subgroup_cursor_cannot_promote_fresh_ahead_of_continuation(self):
        old = replace(request(1, source='listing', fair_group='root', product_lane='new'), fair_subgroup='product-new')
        image = replace(request(2, source='listing', fair_group='root', product_lane='continuation'),
                        fair_subgroup='product-continuation:image')
        cursor = fairness_subgroup_key('listing', 'root')
        snap = replace(fixture(requests=[old, image]), last_subgroup_by_group=((cursor, 'workflow:product-new'),))
        self.assertEqual(choose_next(snap, 100).dispatch.ref, image.ref)
        snap = replace(snap, last_subgroup_by_group=((cursor, 'workflow:product-continuation:image'),))
        self.assertEqual(choose_next(snap, 100).dispatch.ref, image.ref)

    def test_later_fresh_does_not_preempt_old_continuation(self):
        old = request(1, source='listing', fair_group='product-continuation', product_lane='continuation')
        new = request(2, source='listing', fair_group='product-new', product_lane='new')
        self.assertEqual(choose_next(fixture(requests=[new, old], interval=0), 100).dispatch.ref, old.ref)

    def test_source_cursor_cannot_promote_fresh_ahead_of_continuation(self):
        old = request(1, source='one', fair_group='product-continuation', product_lane='continuation')
        new = request(2, source='two', fair_group='product-new', product_lane='new')
        snap = replace(fixture(requests=[old, new], interval=0), last_source='one')
        self.assertEqual(choose_next(snap, 100).dispatch.ref, old.ref)

    def test_idle_alternative_keeps_bound_continuation_moving(self):
        fresh = request(1, source='listing', product_lane='new')
        bound = request(2, source='listing', product_lane='continuation', account='account-0')
        snap = fixture(2, requests=[fresh, bound], interval=0)
        first = choose_next(snap, 100).dispatch
        self.assertEqual((first.ref, first.account), (bound.ref, 'account-0'))
        second = choose_next(apply_in_fixture(snap, first), 100).dispatch
        self.assertEqual((second.ref, second.account), (fresh.ref, 'account-1'))

    def test_group_cursor_cannot_promote_fresh_over_continuation_backlog(self):
        fresh = request(100, source='listing', fair_group='product-new', product_lane='new')
        backlog = [request(i, source='listing', fair_group='product-continuation',
                           product_lane='continuation') for i in range(1, 100)]
        snap = replace(fixture(requests=[fresh, *backlog]), last_group_by_source=(
            ('listing', 'workflow:product-continuation'),))
        self.assertEqual(choose_next(snap, 100).dispatch.ref, backlog[0].ref)

    def test_fresh_does_not_jump_disjoint_resources(self):
        new = request(1, source='listing', account='account-0', fair_group='product-new', product_lane='new')
        old = request(2, source='listing', account='account-1', fair_group='product-continuation', product_lane='continuation')
        self.assertEqual(choose_next(fixture(2, requests=[new, old], interval=0), 100).dispatch.ref, old.ref)

    def test_other_source_without_contention_keeps_primary(self):
        cont = request(1, source='one', account='account-0', product_lane='continuation')
        fresh = request(2, source='two', account='account-1', product_lane='new')
        snap = replace(fixture(2, requests=[cont, fresh], interval=0), last_source='one')
        self.assertEqual(choose_next(snap, 100).dispatch.ref, cont.ref)

    def test_older_fresh_respects_unconfirmed_session_and_bound_account(self):
        unknown = request(0, source='listing', group='same', state='unknown')
        fresh = request(1, source='listing', group='same', account='account-0', product_lane='new')
        cont = request(2, source='listing', account='account-1', product_lane='continuation')
        snap = fixture(2, requests=[unknown, fresh, cont], interval=0)
        self.assertEqual(choose_next(snap, 100).dispatch.ref, cont.ref)
        blocked = resource_update(snap, 'account-1:turn', occupied=1)
        result = choose_next(blocked, 100)
        self.assertIsNone(result.dispatch)
        self.assertIn('earlier_group_request_unfinished', next(d for d in result.deferred if d.ref == fresh.ref).reasons)

    def test_ineligible_bound_continuation_does_not_block_fresh_on_other_account(self):
        cont = request(2, source='listing', account='account-0', product_lane='continuation')
        fresh = request(1, source='listing', account='account-1', product_lane='new')
        snap = resource_update(fixture(2, requests=[fresh, cont], interval=0), 'account-0:turn', occupied=1)
        result = choose_next(snap, 100)
        self.assertEqual((result.dispatch.ref, result.dispatch.account), (fresh.ref, 'account-1'))
        self.assertTrue(any(d.ref == cont.ref for d in result.deferred))

    def test_ready_continuations_keep_group_rotation(self):
        a = request(1, source='listing', fair_group='a', product_lane='continuation')
        b = request(2, source='listing', fair_group='b', product_lane='continuation')
        fresh = request(0, source='listing', fair_group='new', product_lane='new')
        snap = replace(fixture(requests=[fresh, a, b], interval=0),
                       last_group_by_source=(('listing', 'workflow:a'),))
        self.assertEqual(choose_next(snap, 100).dispatch.ref, b.ref)
        snap = replace(snap, last_group_by_source=(('listing', 'workflow:b'),))
        self.assertEqual(choose_next(snap, 100).dispatch.ref, a.ref)

    def test_older_fresh_must_be_ready(self):
        fresh = replace(request(1, source='listing', product_lane='new'), ready_at=101)
        cont = request(2, source='listing', product_lane='continuation')
        self.assertEqual(choose_next(fixture(requests=[fresh, cont], interval=0), 100).dispatch.ref, cont.ref)

    def test_ordinary_work_remains_in_primary_phase(self):
        fresh = request(1, source='listing', product_lane='new')
        ordinary = request(2, source='listing')
        self.assertEqual(choose_next(fixture(requests=[fresh, ordinary], interval=0), 100).dispatch.ref, ordinary.ref)


if __name__=='__main__': unittest.main(verbosity=2)
