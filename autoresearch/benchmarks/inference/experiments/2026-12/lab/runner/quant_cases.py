"""I9 evaluator-side workload. Device codes and routing letters change per case."""
import random

from .core import integer, require

# Public rehearsal only. These examples are independent of the benchmark evaluation set.
CATEGORIES = {
    "机械维修": ("滚轮轴套脱落", "数控机床卡盘松动", "送料机构弹簧断裂", "夹具导轨磨损"),
    "电气维修": ("电机绕组绝缘失效", "接触器线圈烧毁", "供电柜接线端子漏电", "配电箱缺相"),
    "网络运维": ("无线接入点故障", "路由器无法转发数据包", "光纤链路中断", "交换机端口协商失败"),
    "软件维护": ("应用程序内存泄漏", "数据库迁移脚本报错", "业务系统接口返回异常", "程序加载模块失败"),
}
PUBLIC = {
    "机械维修": ("活塞连杆变形", "传动链条脱落"),
    "电气维修": ("漏电保护器动作", "进线电缆断裂"),
    "网络运维": ("无线基站掉线", "网线水晶头松脱"),
    "软件维护": ("应用无法解析配置文件", "系统缺少动态链接库"),
}
CALIBRATION_SEED = 131
WARM = 4
ROUNDS = 3
PER_CLASS = 4
COUNT = ROUNDS * PER_CLASS * len(CATEGORIES)


def cases(seed, *, public=False):
    rng = random.Random(integer(seed, 0))
    rows = []
    for repeat in ([1] if public else range(ROUNDS + 1)):
        names = list(CATEGORIES) * (1 if repeat == 0 else PER_CLASS)
        rng.shuffle(names)
        for category in names:
            choices = list(CATEGORIES)
            rng.shuffle(choices)
            unit = rng.choice(["分拣线", "装配线", "包装线", "仓储线"])
            device = f"{unit}-{rng.randrange(1000000, 9999999)}"
            issue = rng.choice((PUBLIC if public else CATEGORIES)[category])
            options = "，".join(f"{k}：{v}" for k, v in zip("ABCD", choices, strict=True))
            prompt = ("请将工厂故障工单分派给最合适的班组。只输出选项字母 A、B、C 或 D。"
                      f"\n工单：{device}，现场已确认{issue}。\n班组：{options}。\n答案：")
            rows.append(dict(round=repeat, prompt=prompt, category=category,
                             target=choices.index(category)))
    require(len({r["prompt"] for r in rows}) == len(rows), "duplicate prompt")
    return rows
