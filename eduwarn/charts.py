"""Interactive Plotly figures with one consistent, colour-blind-checked palette (dark surface)."""
import numpy as np
import plotly.graph_objects as go
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
GREY, SURFACE, INK, MUTED, GRID = "#6b6b70", "#191919", "#efefef", "#9c9c9c", "#2c2c2f"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]


def style(fig, height=360, title=None, legend=True):
    fig.update_layout(height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=INK, size=13),
                      margin=dict(l=64, r=20, t=78 if title else 30, b=56), showlegend=legend,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      title=dict(text=title, x=0.01, y=0.97, font=dict(size=15)) if title else None)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True)
    return fig


def gauge(risk, threshold):
    high = risk >= threshold
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=risk * 100, number=dict(suffix="%", valueformat=".0f", font=dict(size=46)),
        title=dict(text="▲ Follow-up suggested" if high else "● No alert", font=dict(size=15)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ORANGE if high else BLUE, thickness=0.7),
                   bgcolor=GRID, borderwidth=0, threshold=dict(line=dict(color=INK, width=3), value=threshold * 100))))
    fig = style(fig, 260, legend=False)
    fig.update_layout(margin=dict(l=36, r=36, t=60, b=10))
    return fig


def contributions(labels, values, top=10):
    order = np.argsort(-np.abs(values))[:top][::-1]
    v = np.asarray(values)[order] * 100
    fig = go.Figure(go.Bar(x=v, y=[labels[i] for i in order], orientation="h",
                           marker=dict(color=[ORANGE if x > 0 else BLUE for x in v], cornerradius=4),
                           hovertemplate="%{y}: %{x:+.1f} points<extra></extra>"))
    fig.update_xaxes(title="← lowers risk      percentage points      raises risk →")
    fig = style(fig, 400, "Why this estimate", legend=False)
    fig.update_layout(margin=dict(l=230, t=50))
    return fig


def journey(stage_names, risks, thresholds):
    fig = go.Figure()
    fig.add_scatter(x=stage_names, y=np.asarray(thresholds) * 100, name="alert level",
                    line=dict(color=MUTED, dash="dot", width=2))
    fig.add_scatter(x=stage_names, y=np.asarray(risks) * 100, name="this student", mode="lines+markers+text",
                    text=[f"{r:.0%}" for r in risks], textposition="top center",
                    line=dict(color=BLUE, width=3), marker=dict(size=11))
    fig.update_yaxes(range=[0, 110], title="risk %")
    return style(fig, 320, "Risk journey")


def sankey(stage_names, flags, outcome, positive_name):
    """How students move between alert states over time and where they end up."""
    labels, colors, source, target, value, link_color = [], [], [], [], [], []
    for s in stage_names:
        labels += [f"{s}: alert", f"{s}: no alert"]
        colors += [ORANGE, BLUE]
    end = len(labels)
    labels += [positive_name, f"not {positive_name.lower()}"]
    colors += [YELLOW, GREY]
    cols = [np.where(f, 0, 1) + 2 * i for i, f in enumerate(flags)] + [np.where(outcome == 1, end, end + 1)]
    for a, b in zip(cols, cols[1:]):
        for i in np.unique(a):
            for j in np.unique(b):
                n = int(((a == i) & (b == j)).sum())
                if n:
                    source.append(int(i)); target.append(int(j)); value.append(n)
                    link_color.append("rgba(231,102,36,0.35)" if colors[i] == ORANGE else "rgba(51,140,237,0.28)")
    fig = go.Figure(go.Sankey(node=dict(label=labels, color=colors, pad=18, thickness=16, line=dict(width=0)),
                              link=dict(source=source, target=target, value=value, color=link_color)))
    return style(fig, 430, "Student flow: alerts over time to final outcome", legend=False)


def distribution(risk, y, threshold, positive_name):
    fig = go.Figure()
    for value, name, color in ((0, f"not {positive_name.lower()}", BLUE), (1, positive_name, ORANGE)):
        fig.add_histogram(x=risk[y == value] * 100, name=name, marker_color=color, opacity=0.75,
                          xbins=dict(start=0, end=100, size=5))
    fig.add_vline(x=threshold * 100, line=dict(color=INK, dash="dot"), annotation_text="alert level")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="predicted risk %")
    fig.update_yaxes(title="students")
    return style(fig, 340, "Do the scores separate the two outcomes?")


def map_figure(xyz, risk, persona, outcome_text, selected, three_d=True, color_by="persona"):
    fig = go.Figure()
    Scatter = go.Scatter3d if three_d else go.Scatter

    def trace(mask, name, marker):
        kw = dict(x=xyz[mask, 0], y=xyz[mask, 1], mode="markers", name=name, marker=marker,
                  customdata=np.c_[np.where(mask)[0], risk[mask] * 100, outcome_text[mask]],
                  hovertemplate="student %{customdata[0]}<br>risk %{customdata[1]:.3s}%<br>%{customdata[2]}<extra></extra>")
        if three_d:
            kw["z"] = xyz[mask, 2]
        fig.add_trace(Scatter(**kw))

    size = 3.5 if three_d else 8
    if color_by == "persona":
        trace(persona == -1, "no alert", dict(size=size, color=GREY, opacity=0.55))
        for i, (name, color) in enumerate(zip("ABC", [BLUE, ORANGE, AQUA])):
            if (persona == i).any():
                trace(persona == i, f"persona {name}", dict(size=size, color=color))
    else:
        trace(np.ones(len(risk), bool), "students",
              dict(size=size, color=risk * 100, colorscale=[[0, "#15304d"], [1, "#9ecbff"]], cmin=0, cmax=100,
                   colorbar=dict(title="risk %")))
    pick = dict(x=[xyz[selected, 0]], y=[xyz[selected, 1]], mode="markers", name="selected student",
                marker=dict(size=9 if three_d else 18, color="rgba(0,0,0,0)", line=dict(color=INK, width=3),
                            symbol="circle-open"))
    if three_d:
        pick["z"] = [xyz[selected, 2]]
        fig.update_layout(scene=dict(**{a: dict(showticklabels=False, title="", gridcolor=GRID,
                                                backgroundcolor=SURFACE) for a in ("xaxis", "yaxis", "zaxis")}))
    else:
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
    fig.add_trace(Scatter(**pick))
    return style(fig, 600)


def planner(plan, contacts):
    fig = go.Figure()
    fig.add_scatter(x=plan["n"], y=plan["model"], name="highest risk first", line=dict(color=BLUE, width=3))
    fig.add_scatter(x=plan["n"], y=plan["random"], name="chosen at random", line=dict(color=ORANGE, width=2, dash="dash"))
    fig.add_vline(x=contacts, line=dict(color=INK, dash="dot"), annotation_text="your capacity")
    fig.update_xaxes(title="students contacted")
    fig.update_yaxes(title="expected students retained")
    fig.update_layout(hovermode="x unified")
    return style(fig, 380, "Intervention planner (scenario)")


def fairness(table, metric, title, names):
    fig = go.Figure()
    for policy, color in (("one threshold", BLUE), ("group thresholds", ORANGE)):
        t = table[table.policy == policy]
        fig.add_bar(x=[names(g) for g in t.group], y=t[metric] * 100, name=policy,
                    marker=dict(color=color, cornerradius=4), text=[f"{v:.0%}" for v in t[metric]], textposition="outside")
    fig.update_yaxes(range=[0, 115], title="%")
    return style(fig, 340, title)


def performance(y, probs):
    roc, pr, cal = go.Figure(), go.Figure(), go.Figure()
    for (name, p), color in zip(probs.items(), SERIES):
        fpr, tpr, _ = roc_curve(y, p)
        pre, rec, _ = precision_recall_curve(y, p)
        obs, mean = calibration_curve(y, p, n_bins=8, strategy="quantile")
        roc.add_scatter(x=fpr, y=tpr, name=name, line=dict(color=color, width=2))
        pr.add_scatter(x=rec, y=pre, name=name, line=dict(color=color, width=2))
        cal.add_scatter(x=mean, y=obs, name=name, mode="lines+markers", line=dict(color=color, width=2), marker=dict(size=8))
    for f in (roc, cal):
        f.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=GREY, dash="dot"), showlegend=False, hoverinfo="skip")
    out = []
    for f, t, x, yl in ((roc, "ROC", "false positive rate", "true positive rate"),
                        (pr, "Precision-recall", "recall", "precision"),
                        (cal, "Calibration", "predicted", "observed")):
        f.update_xaxes(title=x)
        f.update_yaxes(title=yl)
        style(f, 440, t)
        f.update_layout(legend=dict(orientation="h", y=-0.22, yanchor="top", x=0), margin=dict(t=45))
        out.append(f)
    return out
