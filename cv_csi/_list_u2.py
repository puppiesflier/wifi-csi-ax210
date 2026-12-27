import os
root = "U:/" + [d for d in os.listdir("U:/") if "论文" in d and len(d)==10][0]
print("root:", root)
for d in sorted(os.listdir(root)):
    print(" ", repr(d), len(d))
p = os.path.join(root, "04_分类与模板方案", "Setting1_同人模板优化")
print("v1 dir exists", os.path.exists(p))
if os.path.exists(p):
    print(os.listdir(p))
p3 = os.path.join(root, "04_分类与模板方案", "Setting1_同人模板优化")
for d in os.listdir(os.path.join(root, "04_分类与模板方案")):
    print("  sub:", repr(d))
