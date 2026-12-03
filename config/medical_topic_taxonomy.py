"""
健康医学常识主题分类辅助。

背景：
    「健康医学常识」知识库的文档名基本遵循 `类别-主题.md` 的命名，
    例如 `药品-维生素的补充.md`、`体检-50项实用医学指标.md`、`医保-门诊慢性病种类.md`。
    文件名前缀是极强的主题先验，导入侧可以用它给 LLM 一个提示，
    并在 LLM 失败时作为兜底主题。
"""

from typing import Optional


# 文件名前缀 → 一级主题类别
PREFIX_TO_CATEGORY = {
    "常识": "健康常识",
    "科普": "医学科普",
    "药品": "用药",
    "用药": "用药",
    "体检": "体检指标",
    "血检": "血液检查",
    "血常规": "血液检查",
    "检查": "医学检查",
    "疫苗": "疫苗",
    "医保": "医保与就医",
    "手术": "手术与术后",
    "癌症": "肿瘤防治",
    "胰岛素抵抗": "代谢与内分泌",
    "冬季心血管预防": "心血管",
}


def split_file_topic(file_title: str) -> tuple[Optional[str], str]:
    """
    把 `药品-维生素的补充` 拆成 ("用药", "维生素的补充")。
    无已知前缀时返回 (None, 原文件名)。
    """
    if not file_title:
        return None, ""

    name = file_title.strip()
    if "-" not in name:
        return None, name

    prefix, rest = name.split("-", 1)
    category = PREFIX_TO_CATEGORY.get(prefix.strip())
    if not category:
        return None, name

    rest = rest.strip()
    # 去掉常见的冗余后缀/前缀词，保留可读主题
    for token in ("的补充", "知识", "指南", "合集", "解读"):
        rest = rest.replace(token, "")

    return category, rest or name


def suggest_topic_from_filename(file_title: str) -> str:
    """
    生成给 LLM 的文件名主题提示，例如：
        `药品-维生素的补充` → "用药 / 维生素"
        `体检-50项实用医学指标` → "体检指标 / 50项实用医学指标"
    无前缀时返回空字符串。
    """
    category, topic = split_file_topic(file_title)
    if not category:
        return ""
    return f"{category} / {topic}"
