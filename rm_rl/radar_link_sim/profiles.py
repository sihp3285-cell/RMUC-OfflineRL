"""Explicit stress assumptions. Link rates and decoder TTL live in the base protocol."""
from dataclasses import replace

from .transport import Link


def scenario(name):
    # Protocol p. 4 gives about 130 ms and <1% for normal referee data.
    # Other segments and all jitter values are bench assumptions.
    links = dict(direct=Link(loss=.008), wireless=Link(jitter=.05),
                 sentry_receiver=Link(latency=.10), sentry_relay=Link(jitter=.04))
    changes = {
        'reference': {},
        'referee_degraded': {'direct': dict(latency=.20, jitter=.025, loss=.03)},
        'wireless_start_30s': {'wireless': dict(active_at=30.)},
        'wireless_relock': {'wireless': dict(outages=((12., 18.), (45., 51.), (150., 159.)))},
        'wireless_delay': {'wireless': dict(latency=.38, jitter=.30, loss=.12)},
        'sentry_relay_loss': {'sentry_relay': dict(outages=((16., 24.), (42., 46.)))},
        'referee_delay': {'direct': dict(latency=.36, jitter=.34, loss=.08)},
        'combined': {
            'wireless': dict(active_at=30., latency=.30, jitter=.22, loss=.12,
                             outages=((51., 57.), (150., 159.))),
            'sentry_relay': dict(latency=.22, jitter=.12, loss=.05, outages=((16., 24.), (42., 46.))),
            'direct': dict(latency=.22, jitter=.12, loss=.04, outages=((36., 38.),)),
        },
    }[name]
    return {edge: replace(link, **changes.get(edge, {})) for edge, link in links.items()}


PROFILES = ('reference','referee_degraded','wireless_start_30s','wireless_relock','wireless_delay',
            'sentry_relay_loss','referee_delay','combined')
