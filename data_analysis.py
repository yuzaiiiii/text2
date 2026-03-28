import pandas as pd
import matplotlib.pyplot as plt
import io

# 设置matplotlib中文显示，解决中文乱码问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 数据读取
# 硬编码的销售数据字符串，实际项目中应改为从文件或数据库读取
data_str = """日期,产品类别,销售额,销量,成本
2025-01-01,电子产品,12500,25,7500
2025-01-02,服装鞋帽,8300,41,4980
2025-01-03,食品饮料,5200,130,2600
2025-01-04,电子产品,15600,31,9400
2025-01-05,家居用品,7100,22,3550
2025-01-06,服装鞋帽,9400,47,5640
2025-01-07,食品饮料,6100,152,3050
2025-01-08,电子产品,14200,28,8500
"""

# 使用pandas的read_csv函数从字符串读取CSV格式数据
df = pd.read_csv(io.StringIO(data_str))
print("=" * 60)
print("1. 数据读取完成")
print("=" * 60)
print("数据前5行:")
print(df.head())
print()

# 2. 数据清洗
print("=" * 60)
print("2. 数据清洗")
print("=" * 60)

# 检查数据框中各列的缺失值数量
missing_values = df.isnull().sum()
print("缺失值检查:")
print(missing_values)

# 将日期列从字符串格式转换为pandas的datetime格式，便于时间序列分析
df['日期'] = pd.to_datetime(df['日期'])

# 计算每行的利润和利润率
# 利润 = 销售额 - 成本
# 利润率 = (利润 / 销售额) * 100（百分比形式）
df['利润'] = df['销售额'] - df['成本']
df['利润率'] = (df['利润'] / df['销售额']) * 100

print("\n清洗后的数据:")
print(df)
print()

# 3. 核心分析
print("=" * 60)
print("3. 核心统计分析")
print("=" * 60)

# 使用describe()方法获取数值型字段的总体统计信息（计数、均值、标准差、最小值、四分位数、最大值）
print("\n总体统计信息:")
print(df[['销售额', '销量', '成本', '利润']].describe())

# 按产品类别分组，使用agg()方法进行多指标汇总统计
# 对销售额、销量、利润计算总和、均值、最大值；对利润率计算均值
# round(2)将结果保留两位小数
category_stats = df.groupby('产品类别').agg({
    '销售额': ['sum', 'mean', 'max'],
    '销量': ['sum', 'mean', 'max'],
    '利润': ['sum', 'mean', 'max'],
    '利润率': 'mean'
}).round(2)

print("\n按产品类别汇总统计:")
print(category_stats)

# 计算数值型变量之间的相关系数，结果保留两位小数
# 相关系数范围[-1, 1]，绝对值越接近1表示相关性越强
correlation = df[['销售额', '销量', '成本', '利润']].corr().round(2)
print("\n数值型变量相关性分析:")
print(correlation)

# 核心结论
print("\n" + "=" * 60)
print("4. 核心结论")
print("=" * 60)

# 计算总销售额、总利润和平均利润率
total_sales = df['销售额'].sum()
total_profit = df['利润'].sum()
avg_profit_rate = df['利润率'].mean().round(2)

print(f"\n总销售额: {total_sales:,.2f} 元")
print(f"总利润: {total_profit:,.2f} 元")
print(f"平均利润率: {avg_profit_rate:.2f}%")

# 找出利润最高的产品类别
# idxmax()返回最大值对应的索引，这里是产品类别名称
best_category = df.groupby('产品类别')['利润'].sum().idxmax()
best_profit = df.groupby('产品类别')['利润'].sum().max()
print(f"\n利润最高的产品类别: {best_category} (总利润: {best_profit:,.2f} 元)")

# 找出销量最高的产品类别
best_sales_vol = df.groupby('产品类别')['销量'].sum().idxmax()
best_vol = df.groupby('产品类别')['销量'].sum().max()
print(f"销量最高的产品类别: {best_sales_vol} (总销量: {best_vol:,} 件)")

# 4. 可视化展示
print("\n" + "=" * 60)
print("5. 可视化展示")
print("=" * 60)

# 图表1: 各产品类别销售额和利润对比（柱状图）
# 展示不同产品类别之间的销售额和利润对比，便于直观分析各品类的盈利能力
fig1, ax1 = plt.subplots(figsize=(12, 6))
# 按产品类别分组，计算销售额和利润的总和
category_data = df.groupby('产品类别')[['销售额', '利润']].sum()

x = range(len(category_data))
width = 0.35  # 柱状图的宽度

# 绘制销售额和利润的分组柱状图
bars1 = ax1.bar([i - width/2 for i in x], category_data['销售额'], width, label='销售额', color='#4A90E2', alpha=0.8)
bars2 = ax1.bar([i + width/2 for i in x], category_data['利润'], width, label='利润', color='#50C878', alpha=0.8)

# 设置图表的标题、标签和样式
ax1.set_xlabel('产品类别', fontsize=12)
ax1.set_ylabel('金额 (元)', fontsize=12)
ax1.set_title('各产品类别销售额与利润对比', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(category_data.index, fontsize=11)
ax1.legend(fontsize=11)
ax1.grid(axis='y', alpha=0.3)  # 添加水平网格线

# 定义函数为柱状图添加数值标签
def add_labels(bars):
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(f'{int(height):,}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 标签向上偏移3个点
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

# 为销售额和利润柱状图添加数值标签
add_labels(bars1)
add_labels(bars2)

plt.tight_layout()  # 自动调整布局
plt.savefig('category_sales_profit.png', dpi=300, bbox_inches='tight')  # 保存高清图片
print("已保存图表: category_sales_profit.png")

# 图表2: 每日销售额趋势（折线图）
# 展示销售额随时间的变化趋势，帮助识别销售高峰和低谷
fig2, ax2 = plt.subplots(figsize=(12, 6))
# 按日期分组，计算每日的销售额总和
daily_sales = df.groupby('日期')['销售额'].sum()

# 绘制折线图，添加数据点标记，填充折线下方区域增强可视化效果
ax2.plot(daily_sales.index, daily_sales.values, marker='o', linewidth=2, markersize=8, color='#E74C3C')
ax2.fill_between(daily_sales.index, daily_sales.values, alpha=0.2, color='#E74C3C')

# 设置图表的标题、标签和样式
ax2.set_xlabel('日期', fontsize=12)
ax2.set_ylabel('销售额 (元)', fontsize=12)
ax2.set_title('每日销售额趋势图', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)  # 添加网格线

# 为每个数据点添加数值标签
for i, v in enumerate(daily_sales.values):
    ax2.annotate(f'{v:,}', 
                (daily_sales.index[i], v), 
                textcoords="offset points", 
                xytext=(0,10),  # 标签向上偏移10个点
                ha='center',
                fontsize=9)

plt.xticks(rotation=45)  # 旋转x轴标签，避免重叠
plt.tight_layout()
plt.savefig('daily_sales_trend.png', dpi=300, bbox_inches='tight')  # 保存高清图片
print("已保存图表: daily_sales_trend.png")

# 图表3: 销量分布饼图
# 展示各产品类别的销量占比，帮助了解不同产品的销售规模分布
fig3, ax3 = plt.subplots(figsize=(10, 8))
# 按产品类别分组，计算销量总和
category_vol = df.groupby('产品类别')['销量'].sum()

# 设置饼图的颜色方案
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
# 绘制饼图，设置标签、百分比格式、颜色和起始角度
wedges, texts, autotexts = ax3.pie(category_vol.values, 
                                   labels=category_vol.index, 
                                   autopct='%1.1f%%',  # 显示百分比，保留1位小数
                                   colors=colors,
                                   startangle=90,  # 设置饼图起始角度
                                   textprops={'fontsize': 12})

# 设置图表标题
ax3.set_title('各产品类别销量占比', fontsize=14, fontweight='bold')

# 美化百分比标签，设置为白色加粗字体，提高可读性
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)

plt.tight_layout()
plt.savefig('sales_volume_pie.png', dpi=300, bbox_inches='tight')  # 保存高清图片
print("已保存图表: sales_volume_pie.png")

print("\n所有图表已生成并保存！")
print("\n" + "=" * 60)
print("分析完成！")
print("=" * 60)

# 显示所有生成的图表
plt.show()
