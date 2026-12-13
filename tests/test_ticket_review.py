from dlt_analyzer_pro.models import Draw
from dlt_analyzer_pro.ticket_review import review_line


def test_review_counts_only_settled_tickets():
    draw = Draw("25001", None, (1, 2, 3, 4, 5), (1, 2))
    hit = [draw.front, draw.back]
    miss = [(6, 7, 8, 9, 10), (3, 4)]
    saved = {"25001": [hit, miss], "25002": [hit]}
    assert "暂无" in review_line(saved, {})
    line = review_line(saved, {"25001": draw})
    assert "1 期 2 注" in line
    assert "2.500" in line and "1.000" in line
    assert "0.714" in line and "0.333" in line
