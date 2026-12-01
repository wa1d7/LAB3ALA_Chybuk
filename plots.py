import matplotlib.pyplot as plt

plt.style.use("default")


def plot_3d(points, labels, title):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=35, c=points[:, 2], cmap="viridis")
    for p, label in zip(points, labels):
        ax.text(p[0], p[1], p[2], str(label), fontsize=7)

    ax.set_title(title)
    plt.show()


def plot_hist(df, ratings_matrix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(df.rating, bins=10, color="purple", alpha=0.6)
    axes[0].set_title("Ratings")

    axes[1].hist(ratings_matrix.count(axis=1), bins=40, color="purple", alpha=0.6)
    axes[1].set_title("Movies rated by one user")

    plt.show()
