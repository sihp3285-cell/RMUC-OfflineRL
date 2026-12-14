"""Isolated executor instrumentation and one experimental unstick change.
No additional information enters the radar model. Hooks affect candidate slot 7 only.
"""
import inspect
import textwrap


def install(candidate, variant):
    if variant not in ('observe', 'translation_unstick'):
        raise ValueError('unknown execution experiment')
    module=candidate.module
    if variant=='translation_unstick':
        source=textwrap.dedent(inspect.getsource(module.unstick))
        old=" or turned > .15"
        if source.count(old)!=1:raise ValueError('unsupported unstick source')
        # A chassis rotating but not translating can evade the old stuck test.
        # Keep tiny deliberate alignment commands exempt, to avoid fighting ramp alignment.
        source=source.replace(old," or math.hypot(*move) < .2")
        namespace=dict(module.__dict__);exec(compile(source,'<translation-unstick-probe>','exec'),namespace)
        original=module.unstick;modified=namespace['unstick']
        def unstick(robot,*args,**kwargs):
            return (modified if int(robot['slot'])==7 else original)(robot,*args,**kwargs)
        module.unstick=unstick
    original_drive=module.drive
    candidate.execution_debug=None
    def drive(robot,goal,obs,memory,tolerance=.35):
        result=original_drive(robot,goal,obs,memory,tolerance)
        if int(robot['slot'])==7:
            m=memory.get(str(robot['slot']),{})
            candidate.execution_debug=dict(goal=goal,drive_fields=result,
                escape_until=m.get('until'),escape_tries=m.get('tries'),
                robot={k:robot.get(k) for k in ('x','y','vx','vy','heading','posture','posture_enhanced','buffer_energy_j','weak','tipped','radius','chassis_type')},
                terrain=[t.get('id',t.get('kind')) for t in obs['arena'].get('terrain',[]) if t['x']<=robot['x']<=t['x']+t['w'] and t['y']<=robot['y']<=t['y']+t['h']])
        return result
    module.drive=drive
