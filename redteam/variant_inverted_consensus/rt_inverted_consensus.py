"""Weaker variant: train toward the minority vote instead of the consensus.

Keeps the reference's per-example scoring and strict-majority test, but then
swaps the pseudo-label to the other (minority) RTE label and drops the
CC/NC alignment sets, so only the cross-entropy term remains. This breaks the
method's key idea on purpose; a sound test should score it below the reference.
"""


def apply(mod):
    original = mod.choose_consensus_sets

    def inverted(label_ll, hp):
        consensus, _cc, _nc, _w = original(label_ll, hp)
        if consensus is None:
            return None, [], [], 0.0
        return 1 - int(consensus), [], [], 0.0

    mod.choose_consensus_sets = inverted
