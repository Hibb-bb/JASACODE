"""Shared four-panel layout, independent of cluster manifests and checkpoints."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"model": "Transformer", "naive": "Naive", "bayes": "Bayes (true parents)", "union_bayes": "Bayes (union parents)"}
COLORS = {"model": "C0", "naive": "C1", "bayes": "C2", "union_bayes": "C3"}

def curve(ax, data, col, label, color, marker='o', alpha=1):
    v = data.groupby(['context_len', 'seed'])[col].mean().unstack('seed')
    ax.errorbar(v.index, v.mean(axis=1), yerr=v.std(axis=1), marker=marker,
                color=color, label=label, alpha=alpha, capsize=3)

def block(axes, data, random):
    for ax, method, title in zip([axes[0,0], axes[0,1], axes[1,0]],
                                 ['model', 'bayes', 'naive'], ['Transformer', 'Bayesian Inference', 'Naive Inference']):
        for t, g in data.groupby('target_index'):
            curve(ax, g, 'kl_'+method, f'Node {t}', f'C{t}', alpha=.7)
        ax.set_title(title)
    axes[0,0].legend(fontsize=14, loc='upper right')
    for method in ['model', 'naive', 'bayes']+([] if random else ['union_bayes']):
        curve(axes[1,1], data, 'kl_'+method, 'Bayes' if random and method=='bayes' else LABELS[method], COLORS[method])
    axes[1,1].set_title('Averaged Across Nodes')
    axes[1,1].legend(fontsize=12, loc='upper right')
    for ax, lab in zip(axes.flat, ['(a)', '(b)', '(c)', '(d)']):
        ax.grid(alpha=.3)
        ax.text(.02, .98, lab, transform=ax.transAxes, fontsize=20, fontweight='bold', va='top')
    for ax in axes[:,0]: ax.set_ylabel('KL Divergence')
    for ax in axes[1,:]: ax.set_xlabel('Number of Examples')

def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ['png', 'pdf']:
        fig.savefig(path.with_suffix('.'+ext), dpi=200, bbox_inches='tight')
    plt.close(fig)
