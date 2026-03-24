import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score


# 聚类分析用户分群
def dm01_聚类分析用户群():
    # 1. 读取数据并查看基本信息
    dataset = pd.read_csv('data/customers.csv')
    dataset.info()
    print('dataset-->\n', dataset)

    # 2. 提取特征数据（第3列和第4列）
    X = dataset.iloc[:, [3, 4]]
    print('X-->\n', X)

    mysse = []
    mysscore = []

    # 3. 评估聚类个数 (测试 K 值从 2 到 10)
    # 评估聚类个数
    for i in range(2, 11):
        mykmeans = KMeans(n_clusters=i)
        mykmeans.fit(X)

        # 获取 SSE (inertia_ 簇内误差平方和)
        mysse.append(mykmeans.inertia_)

        # 计算 SC 系数 (轮廓系数，聚类需要1个以上的类别)
        ret = mykmeans.predict(X)
        mysscore.append(silhouette_score(X, ret))

    # 4. 绘制肘部法图表 (SSE)
    plt.plot(range(2, 11), mysse)
    plt.title('the elbow method')
    plt.xlabel('number of clusters')
    plt.ylabel('mysse')
    plt.grid()
    plt.show()

    # 5. 绘制轮廓系数图表 (SC)
    plt.title('sh')
    plt.plot(range(2, 11), mysscore)
    plt.grid(True)
    plt.show()

    pass

def dm02_聚类分析用户群():
    # 1. 读取并准备数据
    dataset = pd.read_csv('data/customers.csv')
    X = dataset.iloc[:, [3, 4]]

    # 2. 实例化并训练模型（设定 K=5）
    mykmeans = KMeans(n_clusters=5)
    mykmeans.fit(X)
    y_kmeans = mykmeans.predict(X)

    # 3. 绘制不同类别的散点图
    # 把类别是0的，第0类数据，第1列数据，作为x/y，传给plt.scatter函数
    plt.scatter(X.values[y_kmeans == 0, 0], X.values[y_kmeans == 0, 1], s=100, c='red', label='Standard')
    # 把类别是1的，第0类数据，第1列数据，作为x/y，传给plt.scatter函数
    plt.scatter(X.values[y_kmeans == 1, 0], X.values[y_kmeans == 1, 1], s=100, c='blue', label='Traditional')
    # 把类别是2的，第0类数据，第1列数据，作为x/y，传给plt.scatter函数
    plt.scatter(X.values[y_kmeans == 2, 0], X.values[y_kmeans == 2, 1], s=100, c='green', label='Normal')
    plt.scatter(X.values[y_kmeans == 3, 0], X.values[y_kmeans == 3, 1], s=100, c='cyan', label='Youth')
    plt.scatter(X.values[y_kmeans == 4, 0], X.values[y_kmeans == 4, 1], s=100, c='magenta', label='TA')

    # 4. 绘制质心 (Centroids)
    plt.scatter(mykmeans.cluster_centers_[:, 0], mykmeans.cluster_centers_[:, 1], s=300, c='black', label='Centroids')

    # 5. 设置图表细节
    plt.title('Clusters of customers')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    # dm01_聚类分析用户群()
    dm02_聚类分析用户群()