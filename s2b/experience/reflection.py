"""One shared prompt for summarising stage evidence, including negative experience, using the local 8B."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

from s2b.agent import save
from s2b.onboard.reflect import read
from s2b.rua.client import request

from .resets import TRAIN

PROMPT = """你是人形机器人经验库的复核员。根据给出的两行机载观测和多起点反馈，提出适用于不同物体或不同站位的操作原则。每行图从左到右表示一段操作。只能使用可观察的接触条件、相对几何和传感器变化。不得提到特定题名、物体名、颜色名称、编号、坐标、固定距离或成功率。没有看见不能推断成功。选择一个允许的后续动作，尤其关注失败后的复核和退出。每个字段只写一句精练的中文。"""


def prompts():
    def selected(name):
        d = read(TRAIN / "development/shared" / name / "summary.json")
        return [r for r in d["trials"] if r["candidate"] == d["chosen"]["candidate"]]

    hands = selected("hand")
    low = selected("low_view")
    misses = read(TRAIN / "retry/summary.json")["trials"]
    yield (
        "release",
        "检查持续受阻后能否认定落放稳定",
        dict(起点数=len(hands), 转运仍受阻=sum(q["held"] > 0.8 for q in hands), 两行末帧姿态="有差异"),
        ["uncage/003569/0003", "uncage/003584/0003"],
        ["grasp", "position", "release", "observe"],
        ["复核撤手后的稳定性", "只检查闭指", "保持待定"],
    )
    yield (
        "slip",
        "判断负载是否在转运中脱落",
        dict(
            练习条件="掌距和腕部到位，但部分物体没有跟随，加入视觉复核后候选排序变化",
            起点数=len(selected("pair")),
        ),
        ["development/shared/pair/002803/0004", "development/shared/pair/002803/1005"],
        ["grasp", "steady", "transport", "observe"],
        ["联合检查外观与掌距", "只检查掌距", "保持待定"],
    )
    yield (
        "retry",
        "判断空抓后是否立即照原路径再试一次",
        dict(
            练习次数=len(misses),
            触发复看=sum(q["retried"] for q in misses),
            再次尝试后持续持物=sum(q["recovered"] for q in misses),
            备注="同一起点有多种扰动，目标可能已改变姿态",
        ),
        ["retry/shift0/002169/0000", "retry/shift0/003420/0000"],
        None,
        ["退回并暂停重复抓取", "直接重放原抓位", "保持待定"],
    )
    yield (
        "rise",
        "判断能否在试提后就确认低位抓取完成",
        dict(
            起点数=len(low),
            站起后仍有阻力=sum(q["held"] > 0.8 for q in low),
            试提后状态="部分指关节恢复自由闭合",
        ),
        ["crouch/002466/0009", "crouch/002511/0009"],
        ["inspect", "grasp", "lift", "observe"],
        ["起身后再核验", "只检查试提", "保持待定"],
    )
    yield (
        "tread",
        "判断小范围脚部接触是否传递到远端机构",
        dict(接近方式="先站稳，单脚抬高后向前落下", 备注="短暂张开与持续张开不同，暗区面积未能可靠检出"),
        ["pedal/001733/0000", "pedal/001784/0000"],
        None,
        ["先站稳再抬脚并检查远端运动", "只检查脚到位", "保持待定"],
    )


def one(job):
    card, port = job
    key, subject, aggregate, files, phases, choices = card
    root = TRAIN / "reflection" / key
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").is_file():
        return read(root / "result.json")
    sheet = Image.new("RGB", (4 * 282, 2 * 162), "white")
    sources = []
    for y, d in enumerate(files):
        src = TRAIN / d
        frames = read(src / "views.json")
        clock = read(src / "clock.json")
        if phases:
            picks = [src / f"rgb_{round(50 * clock[n][-1]):04d}.png" for n in phases]
        else:
            portions = [0.05, 0.20, 0.26, 0.87] if key == "tread" else [0.06, 0.36, 0.69, 0.98]
            picks = [src / frames[round((len(frames) - 1) * portion)]["image"] for portion in portions]
        for x, path in enumerate(picks):
            with Image.open(path) as img:
                sheet.paste(img.resize((280, 157)), (282 * x, 162 * y))
            sources.append(str(path.relative_to(TRAIN)))
    image = root / "image.png"
    sheet.save(image)
    save(root / "sources.json", sources)
    fields = {k: dict(type="string", maxLength=100) for k in ("条件", "建议", "复核", "停止条件", "局限")}
    fields["动作"] = dict(type="string", enum=choices)
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    os.environ["VLM_PORT"] = str(port)
    response = request(
        PROMPT, dict(现象=subject, 训练反馈=aggregate, 可选动作=choices), image, root, schema=schema
    )
    save(root / "result.json", response)
    return response


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ports", nargs="+", type=int, default=[18700])
    a = p.parse_args()
    cards = list(prompts())
    with ProcessPoolExecutor(len(a.ports)) as pool:
        results = list(pool.map(one, [(r, a.ports[j % len(a.ports)]) for j, r in enumerate(cards)]))
    save(TRAIN / "reflection/summary.json", {r[0]: s for r, s in zip(cards, results, strict=True)})
    for r in results:
        print(r)
