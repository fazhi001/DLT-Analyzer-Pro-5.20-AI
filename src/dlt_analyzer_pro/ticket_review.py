"""Review saved selections, including manual filters, separately from model tests."""


def review_line(saved, draws):
    periods = tickets = front = back = 0
    for issue, selections in saved.items():
        draw = draws.get(issue)
        if draw is None or not selections:
            continue
        periods += 1
        for f, b in selections:
            tickets += 1
            front += len(set(f).intersection(draw.front))
            back += len(set(b).intersection(draw.back))
    if not tickets:
        return "已保存的期次暂无开奖结果。"
    # Expected intersection of two independent k-subsets of an N-set is k²/N.
    return (
        f"已开奖 {periods} 期 {tickets} 注 · 每注平均命中 "
        f"前区 {front/tickets:.3f}（随机期望 {25/35:.3f}）　"
        f"后区 {back/tickets:.3f}（随机期望 {4/12:.3f}）"
    )
