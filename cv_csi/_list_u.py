import os
print(os.path.exists("U:/"))
for d in os.listdir("U:/"):
    print(repr(d), len(d))
