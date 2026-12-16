"""Operator-time measurement from recorded ROS 2 bags (sqlite3 .db3, CDR messages).

tcp_track(bag_dir) -> timestamps and measured TCP positions from /teleop/tcp_actual.
active(bag_dir)    -> (recording time, active time, idle at start, idle at end) in seconds.
Active time = first to last moment the TCP is more than 5 mm from its start/end pose,
so idle time with the recorder left open is not counted.

Example:
  python3 -c "from operator_time import active; print(active('data/bags_clean_table/demo124'))"
"""
import sqlite3, struct, glob, json, os, sys
import numpy as np
def tcp_track(bagdir):
    ts=[];xyz=[]
    for db in sorted(glob.glob(os.path.join(bagdir,'bag','*.db3'))):
        con=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
        r=con.execute("select id from topics where name='/teleop/tcp_actual'").fetchone()
        if not r: continue
        for t,data in con.execute('select timestamp,data from messages where topic_id=? order by timestamp',(r[0],)):
            L=struct.unpack_from('<I',data,4+8)[0]; off=12+L; off+=(-off)%8
            x,y,z=struct.unpack_from('<3d',data,4+off); ts.append(t/1e9); xyz.append((x,y,z))
        con.close()
    return np.array(ts),np.array(xyz)
def active(bagdir,thr=0.005):
    ts,p=tcp_track(bagdir)
    if len(ts)<10: return None
    # moved more than thr (5 mm) from the start pose / end pose
    d0=np.linalg.norm(p-p[0],axis=1); d1=np.linalg.norm(p-p[-1],axis=1)
    i0=np.argmax(d0>thr); i1=len(p)-1-np.argmax(d1[::-1]>thr)
    ep=json.load(open(os.path.join(bagdir,'episode.json')))
    wall=(ep['finished_unix_ns']-ep['started_unix_ns'])/1e9
    return wall, ts[i1]-ts[i0], ts[i0]-ts[0], ts[-1]-ts[i1]
