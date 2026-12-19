import sys, cv2, numpy as np
sys.path.insert(0,'.')
from live_imitation.table_objects import TableFinder
from live_imitation.placement import Layout
from live_imitation.guide_window import render
S='./archive/side_quests/05_table_finder_prototypes/'
f=TableFinder(); f.set_reference(cv2.imread('results/table/empty_table.png')); L=Layout.load('config/layouts/cube_6_3.json')
rng=np.random.default_rng(0); shapes=set()
base=cv2.imread('results/table/last_check.png') if False else cv2.imread('results/table/empty_table.png')
for i in range(30):
    noisy=np.clip(base.astype(np.int16)+rng.normal(0,3,base.shape),0,255).astype(np.uint8)   # camera noise between frames
    shapes.add(render(f,L,noisy,'A2').shape)
shapes.add(render(f,L,cv2.flip(base,1),'A2').shape)
print(sorted(shapes))
