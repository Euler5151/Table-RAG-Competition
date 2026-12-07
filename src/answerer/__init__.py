# -*- coding: utf-8 -*-
"""FR-6 三条作答链路的实现包。

structure 题不在此包内：它的 JSON 由 range_parser + structure_assembler 确定性组装，
不需要模型直接产出，也不参与投票（FR-6.1 / FR-8.2）。
"""


class AnswerError(RuntimeError):
    """作答链路缺少必要输入（页图、表格上下文）或结果不可用。"""
