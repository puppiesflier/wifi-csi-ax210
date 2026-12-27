import os
root = "U:/" + [d for d in os.listdir("U:/") if "论文" in d and len(d)==10][0]
p = os.path.join(root, "04_分类与模板方案", "Setting1_同人模板优化", "v3_文件级动作共识")
for f in os.listdir(p):
    print(repr(f))
p2 = os.path.join(root, "04_分类与模板方案", "Setting1_同人模板优化", "v3_文件级动作共识", "logs")
if os.path.exists(p2):
    for f in os.listdir(p2): print("  log:", f)
p3 = os.path.join(root, "07_代码与模型", "核心训练与推理代码")
for f in os.listdir(p3): print("code:", f)
p4 = os.path.join(root, "05_图表")
for f in os.listdir(p4): print("fig:", f)
