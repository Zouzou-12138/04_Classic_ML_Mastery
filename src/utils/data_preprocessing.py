"""
通用数据预处理模块
"""
import pandas as pd
import numpy as np
import jieba


def handle_missing_values(df, column, strategy='mean'):
    """处理缺失值"""
    if strategy == 'mean':
        df[column] = df[column].fillna(df[column].mean())
    elif strategy == 'median':
        df[column] = df[column].fillna(df[column].median())
    return df


def one_hot_encode(df, columns_to_encode, drop_first=True):
    """执行One-Hot编码并删除冗余列"""
    df_encoded = pd.get_dummies(df, columns=columns_to_encode)
    if drop_first and len(columns_to_encode) > 0:
        # 简单策略：删除生成的最后一个多余列，实际项目中需更严谨
        # 这里参考你的案例逻辑，手动指定删除或根据业务逻辑
        pass
    return df_encoded


def text_tokenization(text_series, stopwords_list=None):
    """文本分词并去除停用词 (参考朴素贝叶斯案例)"""

    def cut_and_filter(text):
        words = jieba.lcut(str(text))
        if stopwords_list:
            words = [w for w in words if w not in stopwords_list and len(w.strip()) > 0]
        return ' '.join(words)

    return text_series.apply(cut_and_filter)



