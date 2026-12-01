"""Inventory and navigate the explicitly scoped Data3 project directories."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess

from spatial_finalize import evidence, require, save


def inventory(project, repository):
    project = project.resolve()
    current = project / "libero_spatial_action_consequence_20261116"
    controlled = project / "controlled_action_consequence_20261115"
    output = current / "revision_20261118/directory"
    require(not output.exists(), "Directory disposition already exists")
    processes = subprocess.check_output(["ps", "-eo", "user,pid,ppid,stat,lstart,args"], text=True)
    locks = subprocess.run(["lslocks", "--output", "COMMAND,PID,TYPE,MODE,PATH"],
                           capture_output=True, text=True)
    require(not any("spatial_revision.py worker" in line or "controlled_model.py" in line
                    for line in processes.splitlines()), "Collection processes are still active")
    output.mkdir()
    (output / "processes.txt").write_text(processes, encoding="utf-8")
    (output / "locks.txt").write_text(locks.stdout + locks.stderr, encoding="utf-8")
    scoped = [current, controlled, project / "audits", project / ".uv-cache"]
    reference_targets = [repository / "plans", repository / "prompts", controlled / "inventory"]
    reference_targets.extend(repository.glob("*.py"))
    reference_targets.extend((current / "revision_20261118").glob("*.json"))
    entries = []
    file_inventory = output / "files.jsonl"
    with file_inventory.open("w", encoding="utf-8") as stream:
        for root in scoped:
            require(root.resolve() == root and project in root.parents and root.is_dir(),
                    f"Inventory path outside allowed root {root}")
            for path in sorted(root.iterdir()):
                if path == output:
                    continue
                count = 0
                size = 0
                symlinks = 0
                inode_bytes = {}
                # Keep the inventory bounded for the large immutable raw tree.
                # The full raw/commit coverage is independently indexed by the
                # final audit. Directory inventory records aggregate counts for
                # large data subtrees and enumerates smaller evidence trees.
                aggregate_only = path.is_dir() and (
                    path.name in {"raw", "controlled_action_consequence_20261115"}
                    or path.stat().st_size > 2 * 1024 * 1024)
                walk = os.walk(path, followlinks=False) if path.is_dir() and not path.is_symlink() and not aggregate_only else []
                files = [path] if path.is_file() else []
                if aggregate_only:
                    result = subprocess.run(["find", str(path), "-type", "f", "-printf", "%s\\n"],
                                            capture_output=True, text=True, check=False)
                    sizes = [int(value) for value in result.stdout.split() if value.isdigit()]
                    count = len(sizes)
                    size = sum(sizes)
                    stream.write(json.dumps({"path": str(path), "aggregate": True, "files": count,
                                             "bytes": size}, ensure_ascii=False) + "\n")
                for directory, directories, names in walk:
                    directories[:] = [name for name in directories
                                      if not (Path(directory) / name).is_symlink() and
                                      output not in (Path(directory) / name).parents and Path(directory) / name != output]
                    files.extend(Path(directory) / name for name in names)
                for item in files:
                    if item.is_symlink():
                        symlinks += 1
                        continue
                    stat = item.stat()
                    count += 1
                    size += stat.st_size
                    inode_bytes[(stat.st_dev, stat.st_ino)] = stat.st_size
                    stream.write(json.dumps({"path": str(item), "bytes": stat.st_size,
                                             "device": stat.st_dev, "inode": stat.st_ino}, ensure_ascii=False) + "\n")
                # Textual path references are retained as examples, while the
                # audit's raw/commit index provides complete artifact bindings.
                if shutil.which("rg"):
                    result = subprocess.run(["rg", "-l", "-F", "--glob", "*.json", "--glob", "*.md",
                        "--glob", "*.py", "--glob", "*.jsonl", "--max-filesize", "2M",
                        str(path), *(str(p) for p in reference_targets)], capture_output=True, text=True)
                    references = [line for line in result.stdout.splitlines() if str(output) not in line][:20]
                else:
                    references = []
                    needle = str(path)
                    for target in reference_targets:
                        if target.is_file() and target.stat().st_size <= 2 * 1024 * 1024:
                            try:
                                if needle in target.read_text(encoding="utf-8", errors="ignore"):
                                    references.append(str(target))
                            except OSError:
                                pass
                        if len(references) >= 20:
                            break
                held = [line for line in locks.stdout.splitlines() if str(path) in line]
                active = [line for line in processes.splitlines() if str(path) in line]
                if root == controlled:
                    purpose = "历史 controlled 证据及运行资产"
                    reason = "用户明确要求旧 controlled 根和旧失败证据原位保留"
                elif root.name == "audits":
                    purpose = "已交付 CPU 独立审计"
                    reason = "既有研究报告引用此审计绝对路径"
                elif root.name == ".uv-cache":
                    purpose = "本项目 uv 缓存"
                    reason = "运行环境使用的缓存路径，保留以支持离线复现"
                else:
                    purpose = "Spatial 正式数据、恢复、运行记录或历史交付"
                    reason = "正式 manifest、execution、旧交付或失败 provenance 的路径组成部分"
                entries.append({"path": str(path), "scope_root": str(root), "purpose": purpose,
                    "active_process_matches": active[:20], "held_locks": held,
                    "reference_examples": references, "unique_evidence_presumed": root.name != ".uv-cache",
                    "files": count, "bytes": size, "inode_deduplicated_bytes": sum(inode_bytes.values()),
                    "symlinks": symlinks, "disposition": "retained_in_place", "reason": reason})
    path_map = [{"source": item["path"], "destination": item["path"], "action": "retain",
                 "reason": item["reason"]} for item in entries]
    navigation = project / "实验导航"
    navigation.mkdir(exist_ok=True)
    groups = [
        ("08_20261115_受控原生候选", controlled,
         "旧两任务 pilot、原生候选协议与历史失败。入口为 inventory/experiments_inventory.md 和 qa。"),
        ("09_20261116_LIBERO_Spatial", current,
         "80 个固定正式来源。旧 pilot 证据与旧失败保留在原路径。最新结论见 revision_20261118/DELIVERY.md。"),
        ("10_20261119_恢复修订与固定扩展", current / "revision_20261118",
         "先读 DELIVERY.md，再读 final_audit/audit_summary.json 和 final_audit/development_gate.json。")]
    created = []
    for name, target, description in groups:
        directory = navigation / name
        directory.mkdir(exist_ok=True)
        link = directory / "全部产物"
        relative = os.path.relpath(target, directory)
        if link.is_symlink():
            require(os.readlink(link) == relative, "Existing navigation link conflicts")
        else:
            require(not link.exists(), "Navigation path conflict")
            link.symlink_to(relative, target_is_directory=True)
            created.append(str(link))
        (directory / "README.md").write_text(f"# {name}\n\n{description}\n\n[全部产物](全部产物/)\n", encoding="utf-8")
    for readme in (navigation / "README.md", project / "README.md"):
        old = readme.read_text(encoding="utf-8") if readme.exists() else "# 项目导航\n"
        require("2026-11-19 原生候选与 Spatial 入口" not in old, "Navigation already appended")
        backup = output / ("navigation_README.before.md" if readme.parent == navigation else "project_README.before.md")
        backup.write_bytes(readme.read_bytes() if readme.exists() else b"")
        prefix = "" if readme.parent == navigation else "实验导航/"
        append_text = "\n## 2026-11-19 原生候选与 Spatial 入口\n\n" + "\n".join(
            f"- [{name}]({prefix}{name}/README.md)" for name, _, _ in groups) + "\n"
        readme.write_text(old + append_text, encoding="utf-8")
    save(output / "inventory.json", {"time": datetime.now(timezone.utc).isoformat(),
         "scope": [str(path) for path in scoped], "items": entries,
         "actual_moves": 0, "retained_in_place": len(entries), "created_navigation_links": created,
         "files_index": evidence(file_inventory)})
    save(output / "path_map.json", path_map)
    save(output / "rollback.json", {"actual_moves": [], "reverse_moves": [],
         "navigation_links_created": created,
         "readme_backups": [evidence(output / name) for name in ("navigation_README.before.md", "project_README.before.md")],
         "instructions": "无物理移动。回滚导航时仅移除本清单中的新链接，并用 before 备份恢复两个导航 README。数据路径不变。"})
    rows = ["# 服务器目录整理", "", "导航整理完成，物理移动为 0。", "",
            f"共 {len(entries)} 项保持原位，新增 {len(created)} 个导航链接。", "",
            "本次可见的 11 月 15 日后根条目为 Spatial、旧 controlled、CPU 审计及 uv 缓存，均有明确用途。",
            "正式与历史证据的绝对路径构成现有来源绑定，旧 controlled 根受明确保留规则约束。", "",
            "|路径|文件数|字节数|处置理由|", "|---|---|---|---|"]
    rows += [f"|{e['path']}|{e['files']}|{e['bytes']}|{e['reason']}|" for e in entries]
    (output / "README.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(json.dumps({"actual_moves": 0, "retained_in_place": len(entries), "navigation_links": len(created)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    inventory(args.project, args.repository)


if __name__ == "__main__":
    main()
