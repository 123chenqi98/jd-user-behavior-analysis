import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
import jieba
from collections import Counter
from wordcloud import WordCloud

df = pd.read_csv(r'data/raw_data/UserBehavior--1.csv', encoding='gb18030')
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())

print("重复值数量:", df.duplicated().sum())

print("缺失值统计:")
print(df.isnull().sum())

df['address'] = df['address'].fillna('未知')
df['comment'] = df['comment'].fillna('无评论')

df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
df = df.dropna(subset=['timestamp'])

df['date'] = df['timestamp'].dt.date
df['hour'] = df['timestamp'].dt.hour
df['month'] = df['timestamp'].dt.month
df['weekday'] = df['timestamp'].dt.day_name()

print("goods_id负值数量:", df[df['goods_id'] < 0].shape[0])

print("购买行为中price=0的数量:", df[(df['behavior']=='buy') & (df['price']==0)].shape[0])
df = df[~((df['behavior']=='buy') & (df['price']==0))]

print("购买行为中amount=0的数量:", df[(df['behavior']=='buy') & (df['amount']==0)].shape[0])

print("行为类型分布:")
print(df['behavior'].value_counts())

df['sales'] = df['price'] * df['amount']
df.to_csv('data/clean_data/clean_jd_data.csv', index=False, encoding='utf-8-sig')

behavior_count = df['behavior'].value_counts()
print("用户行为分布:")
print(behavior_count)

behavior_count.plot(kind='bar')
plt.title('User Behavior Distribution')
plt.xlabel('Behavior')
plt.ylabel('Count')
plt.savefig('visualization/user_behavior_dist.png')
plt.close()

behavior_count.plot(
    kind='pie',
    autopct='%1.1f%%',
    figsize=(8,8)
)
plt.ylabel('')
plt.title('Behavior Ratio')
plt.savefig('visualization/behavior_ratio.png')
plt.close()

pv = behavior_count['pv']
cart = behavior_count['cart']
fav = behavior_count['fav']
buy = behavior_count['buy']

cart_rate = cart / pv
fav_rate = fav / pv
buy_rate = buy / pv

print("加购率：", cart_rate)
print("收藏率：", fav_rate)
print("购买率：", buy_rate)

daily_behavior = df.groupby('date').size()
print("日行为趋势:")
print(daily_behavior)

daily_behavior.plot(figsize=(12,6))
plt.title('Daily User Activity')
plt.xlabel('Date')
plt.ylabel('Count')
plt.savefig('visualization/daily_activity.png')
plt.close()

hour_behavior = df.groupby('hour').size()
print("小时行为趋势:")
print(hour_behavior)

hour_behavior.plot(figsize=(12,6))
plt.title('Hourly Activity')
plt.xlabel('Hour')
plt.ylabel('Count')
plt.savefig('visualization/hourly_activity.png')
plt.close()

top_goods = df[df['behavior']=='buy'].groupby('goods_id')['amount'].sum().sort_values(ascending=False).head(10)
print("TOP销量商品:")
print(top_goods)

top_goods.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Goods by Sales Volume')
plt.xlabel('Goods ID')
plt.ylabel('Sales Volume')
plt.savefig('visualization/top_goods_sales.png')
plt.close()

top_sales_goods = df.groupby('goods_id')['sales'].sum().sort_values(ascending=False).head(10)
print("TOP销售额商品:")
print(top_sales_goods)

top_sales_goods.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Goods by Revenue')
plt.xlabel('Goods ID')
plt.ylabel('Revenue')
plt.savefig('visualization/top_goods_revenue.png')
plt.close()

top_category = df['category_id'].value_counts().head(10)
print("TOP热门品类:")
print(top_category)

top_category.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Categories by Activity')
plt.xlabel('Category ID')
plt.ylabel('Count')
plt.savefig('visualization/top_category_activity.png')
plt.close()

category_sales = df.groupby('category_id')['sales'].sum().sort_values(ascending=False).head(10)
print("TOP销售品类:")
print(category_sales)

category_sales.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Categories by Revenue')
plt.xlabel('Category ID')
plt.ylabel('Revenue')
plt.savefig('visualization/top_category_revenue.png')
plt.close()

user_sales = df.groupby('user_id')['sales'].sum().sort_values(ascending=False).head(10)
print("高消费用户TOP10:")
print(user_sales)

user_sales.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Users by Revenue')
plt.xlabel('User ID')
plt.ylabel('Revenue')
plt.savefig('visualization/top_users_revenue.png')
plt.close()

top_buy_users = df[df['behavior']=='buy']['user_id'].value_counts().head(10)
print("高频购买用户TOP10:")
print(top_buy_users)

top_buy_users.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Users by Purchase Frequency')
plt.xlabel('User ID')
plt.ylabel('Purchase Count')
plt.savefig('visualization/top_users_frequency.png')
plt.close()

avg_order_value = df[df['behavior']=='buy']['sales'].sum() / len(df[df['behavior']=='buy'])
print("客单价:", avg_order_value)

user_total_sales = df.groupby('user_id')['sales'].sum()
print("用户消费统计:")
print(user_total_sales.describe())

user_level = pd.cut(
    user_total_sales,
    bins=[0,50,200,1000,10000],
    labels=['低消费','中消费','高消费','超级用户']
)
print("用户消费分层:")
print(user_level.value_counts())

buy_df = df[df['behavior']=='buy'].copy()

snapshot_date = buy_df['timestamp'].max() + pd.Timedelta(days=1)
print("快照日期:", snapshot_date)

R = buy_df.groupby('user_id')['timestamp'].max()
R = (snapshot_date - R).dt.days
print("R值(最近购买间隔):")
print(R.head())

F = buy_df.groupby('user_id').size()
print("F值(购买频率):")
print(F.head())

M = buy_df.groupby('user_id')['sales'].sum()
print("M值(累计消费):")
print(M.head())

rfm = pd.concat([R,F,M], axis=1)
rfm.columns = ['R','F','M']

rfm['R_score'] = rfm['R'].apply(
    lambda x: 1 if x <= rfm['R'].median() else 0
)
rfm['F_score'] = rfm['F'].apply(
    lambda x: 1 if x >= rfm['F'].median() else 0
)
rfm['M_score'] = rfm['M'].apply(
    lambda x: 1 if x >= rfm['M'].median() else 0
)

rfm['RFM'] = (
    rfm['R_score'].astype(str) +
    rfm['F_score'].astype(str) +
    rfm['M_score'].astype(str)
)
print("RFM得分:")
print(rfm.head())
print("RFM分布:")
print(rfm['RFM'].value_counts())

def rfm_label(x):
    if x == '111':
        return '核心价值用户'
    elif x == '110':
        return '高潜力用户'
    elif x == '101':
        return '高消费流失预警用户'
    elif x == '100':
        return '一般发展用户'
    elif x == '011':
        return '重点保持用户'
    elif x == '010':
        return '一般保持用户'
    elif x == '001':
        return '高消费沉睡用户'
    else:
        return '流失用户'

rfm['label'] = rfm['RFM'].apply(rfm_label)
label_count = rfm['label'].value_counts()
print("用户分层结果:")
print(label_count)

label_count.plot(
    kind='bar',
    figsize=(12,6)
)
plt.title('RFM User Segmentation')
plt.xlabel('User Segment')
plt.ylabel('Count')
plt.savefig('visualization/rfm_user_segment.png')
plt.close()

area_active = df['address'].value_counts().head(10)
print("地区活跃度TOP10:")
print(area_active)

area_active.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Active Areas')
plt.xlabel('Area')
plt.ylabel('Activity Count')
plt.savefig('visualization/area_activity.png')
plt.close()

area_sales = df.groupby('address')['sales'].sum().sort_values(ascending=False).head(10)
print("地区销售额TOP10:")
print(area_sales)

area_sales.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Areas by Revenue')
plt.xlabel('Area')
plt.ylabel('Revenue')
plt.savefig('visualization/area_revenue.png')
plt.close()

area_buy = df[df['behavior']=='buy']['address'].value_counts().head(10)
print("地区购买次数TOP10:")
print(area_buy)

area_buy.plot(kind='bar', figsize=(12,6))
plt.title('Top 10 Areas by Purchase Count')
plt.xlabel('Area')
plt.ylabel('Purchase Count')
plt.savefig('visualization/area_purchase.png')
plt.close()

device_active = df['device'].value_counts()
print("设备活跃度:")
print(device_active)

device_active.plot(kind='bar', figsize=(12,6))
plt.title('Device Activity Distribution')
plt.xlabel('Device')
plt.ylabel('Count')
plt.savefig('visualization/device_activity.png')
plt.close()

device_buy = df[df['behavior']=='buy']['device'].value_counts()
print("设备购买次数:")
print(device_buy)

device_buy.plot(kind='bar', figsize=(12,6))
plt.title('Device Purchase Distribution')
plt.xlabel('Device')
plt.ylabel('Purchase Count')
plt.savefig('visualization/device_purchase.png')
plt.close()

device_sales = df.groupby('device')['sales'].sum().sort_values(ascending=False)
print("设备销售额:")
print(device_sales)

device_sales.plot(kind='bar', figsize=(12,6))
plt.title('Device Revenue Distribution')
plt.xlabel('Device')
plt.ylabel('Revenue')
plt.savefig('visualization/device_revenue.png')
plt.close()

device_conversion = device_buy / device_active
print("设备转化率:")
print(device_conversion)

comment_df = df[df['comment'] != '无评论'].copy()
print("有效评论数量:", comment_df.shape[0])

text = ''.join(comment_df['comment'].astype(str))
words = jieba.lcut(text)
print("分词结果(前50个):")
print(words[:50])

stopwords = ['的','了','很','也','是','都',
    '一个','这个','就是','还是',
    '什么','没有','不是','知道']
words = [w for w in words if w not in stopwords and len(w) > 1]
word_count = Counter(words)
print("高频词TOP20:")
print(word_count.most_common(20))

wc = WordCloud(
    font_path='simhei.ttf',
    width=1000,
    height=600
)
wc.generate(' '.join(words))

plt.figure(figsize=(12,6))
plt.imshow(wc)
plt.axis('off')
plt.savefig('visualization/comment_wordcloud.png')
plt.close()

df.to_csv(
    'data/clean_data/jd_analysis_final.csv',
    index=False,
    encoding='utf-8-sig'
)

rfm.to_csv(
    'data/clean_data/jd_rfm_result.csv',
    encoding='utf-8-sig'
)

print("分析完成！")