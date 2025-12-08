import matplotlib.pyplot as plt

def plot_categorical_groupby_stats(df, cat_cols, target_col, stats=['median', 'std'], figsize=(12, 4)):
    """
    Plot groupby statistics for categorical columns.
    """
    for col in cat_cols:
        grouped = df.groupby(col, observed=True)[target_col].agg(stats).reset_index()
        fig, axes = plt.subplots(1, len(stats), figsize=(figsize[0]//len(stats)*len(stats), figsize[1]))
        
        # Handle single stat case
        if len(stats) == 1:
            axes = [axes]
        
        for ax, metric in zip(axes, stats):
            grouped.plot(x=col, y=metric, ax=ax, kind='bar', legend=False)
            ax.set_title(f'{col} - {metric.capitalize()} {target_col}')
            
            # Add value annotations on bars
            for bar in ax.patches:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.show()
