from src.common import *
import habitat_sim as hs, quaternion
from experiments.perception.views import view_index, observations, position
view = view_index()
out=observations(view);out.mkdir(exist_ok=True)
routes=json.loads(Path('inputs/routes.json').read_text())['eval']
for scene in dict.fromkeys(r['scene_id'] for r in routes):
    config=hs.SimulatorConfiguration()
    config.scene_id=str(Path('src/ETPNav/data/scene_datasets')/scene)
    config.gpu_device_id=int(os.environ.get('RENDER_GPU','0'))
    config.enable_physics=False
    config.load_semantic_mesh=False
    agent=hs.agent.AgentConfiguration()
    for key,kind in [('rgb',hs.SensorType.COLOR),('depth',hs.SensorType.DEPTH)]:
        spec=hs.CameraSensorSpec()
        spec.uuid=key;spec.sensor_type=kind;spec.resolution=[224,224];spec.position=[0.,1.25,0.];spec.hfov=90
        agent.sensor_specifications.append(spec)
    with hs.Simulator(hs.Configuration(config,[agent])) as sim:
        for i,r in enumerate(routes):
            if r['scene_id']!=scene:continue
            f=out/f'{i}.npz'
            if f.exists():continue
            rgb=[];depth=[]
            for j in range(12):
                rot=quaternion.from_float_array(np.roll(r['start_rotation'],1))*quaternion.from_rotation_vector([0,j*np.pi/6,0])
                st=hs.AgentState();st.position=position(r, view, sim.pathfinder);st.rotation=rot
                sim.get_agent(0).set_state(st)
                z=sim.get_sensor_observations()
                rgb.append(z['rgb'][:,:,:3].copy());depth.append(z['depth'].astype('float16'))
            np.savez_compressed(f,rgb=rgb,depth=depth)
        print('rendered',scene,flush=True)
