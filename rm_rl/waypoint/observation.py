"""Retained conservative radar input contract; reject incompatible experiments."""
from rm_rl.waypoint import radar, protocol27, multiteacher, multiteacher_v2, multiteacher_v3, multiteacher_v4, multiteacher_v3_aligned, multiteacher_v3_recovery
MULTI_SCHEMAS={m.SCHEMA:m for m in (multiteacher,multiteacher_v2,multiteacher_v3,multiteacher_v4,multiteacher_v3_aligned,multiteacher_v3_recovery)}
SCHEMAS=(radar.SCHEMA, protocol27.SCHEMA, *MULTI_SCHEMAS)


def description(schema):
    if schema in MULTI_SCHEMAS:
        module=MULTI_SCHEMAS[schema]
        return module.FEATURE_DIM, module.contract()
    if schema == protocol27.SCHEMA:
        return protocol27.FEATURE_DIM, protocol27.contract()
    if schema!=radar.SCHEMA:
        raise ValueError(f'unsupported radar observation schema: {schema}')
    return radar.FEATURE_DIM,radar.contract()


def adapter(schema,config,team,seed):
    description(schema)
    if schema in MULTI_SCHEMAS:
        return MULTI_SCHEMAS[schema].MultiAdapter(config,team,seed)
    if schema == protocol27.SCHEMA:
        from .protocol27_sim import ProtocolAdapter
        return ProtocolAdapter(config,team,seed)
    return radar.RadarAdapter(config,team,seed)


def reader(schema):
    description(schema)
    return protocol27.value if schema in (protocol27.SCHEMA, *MULTI_SCHEMAS) else radar.value


def field_index(schema, name):
    description(schema)
    return (protocol27.FIELD_INDEX if schema in (protocol27.SCHEMA, *MULTI_SCHEMAS) else radar.FIELD_INDEX)[name]
