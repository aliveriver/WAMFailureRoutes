from pathlib import Path

p = Path("/home/Data3/duankaidi/WAMFailureRoutes/libero_spatial_action_consequence_20261116")
print("exists", p.exists())
print("is_symlink", p.is_symlink())
print("resolve", p.resolve())
print("absolute", p.absolute())
q = Path("/home/Data3")
print("Data3 is_symlink", q.is_symlink(), q.resolve())
