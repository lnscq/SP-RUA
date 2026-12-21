"""Chinese names for post-hoc reports and films. Never imported by the agent."""

GROUPS = {
    "Upper-Body-Manipulation": (
        "上肢操作",
        [
            "打开微波炉再关上",
            "合上笔记本电脑",
            "拉开顶层抽屉",
            "拿起桌上的物体放入盒中",
            "按下门把手并推开门",
            "把柜顶蜡烛扔进垃圾桶",
        ],
    ),
    "Lower-Body-Control": (
        "下肢控制",
        ["推开门", "把地面物体向前踢", "把球踢进球门", "推开门", "跨过障碍物", "踩踏板打开垃圾桶盖"],
    ),
    "Long-Horizon-Execution": (
        "长序列执行",
        [
            "掀开马桶盖并放入皮搋子",
            "取出抽屉里的瓶子装箱并搬上桌",
            "把洗手液放入水槽下的柜子",
            "把柜顶的瓶子放入冰箱并关门",
            "蜡烛放碗里，再把杯子放进左上抽屉并关上",
            "拉开顶层抽屉并放入罐子",
        ],
    ),
    "Bimanual-Coordination": (
        "双手协作",
        [
            "把桌上的箱子搬上手推车",
            "抬起凳子并搬运",
            "把箱子移到下层搁板",
            "从地上抱起箱子",
            "把柜顶的箱子搬到桌上",
            "把地上的箱子搬到桌上",
        ],
    ),
    "Whole-Body-Coordination": (
        "全身协调",
        [
            "把椅子推向书桌",
            "将工作台上的沙漏放入底层抽屉",
            "把柜子里的瓶子扔进垃圾桶",
            "把桌上的瓶子扔进垃圾桶",
            "从地上拿起酸奶瓶并持物站起",
            "把手推车推入车库",
        ],
    ),
    "Postural-Adaptation": (
        "姿态适应",
        [
            "把桌上杯子移到下层搁板",
            "把罐子移到下层搁板",
            "把罐子移到上层搁板",
            "从地上提起篮子",
            "把推车顶层的刷子移到底层",
            "把地上的浇水壶放到桌上",
        ],
    ),
}


def category(task):
    return GROUPS[task.split("/")[0]][0]


def title(task):
    group, num = task.split("/")
    return GROUPS[group][1][int(num.removeprefix("task")) - 1]


def key(task):
    group, num = task.split("/")
    return f"{list(GROUPS).index(group) + 1}.{num.removeprefix('task')}"


def video_name(row):
    return "pass1/" + row["task"] + "/" + row["scene"] + ".mp4"
