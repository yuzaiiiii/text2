import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import logging

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_analysis.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 设置中文显示 - 增加更多中文字体以提高兼容性
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def main():
    """主函数：执行数据分析的完整流程"""
    try:
        # 1. 数据读取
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

        # 读取CSV数据并进行基本验证
        try:
            df = pd.read_csv(io.StringIO(data_str))
            logger.info("数据读取完成")
        except Exception as e:
            logger.error(f"数据读取失败: {str(e)}")
            raise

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

        # 检查缺失值
        missing_values = df.isnull().sum()
        print("缺失值检查:")
        print(missing_values)
        
        # 如果存在缺失值，记录警告
        if missing_values.sum() > 0:
            logger.warning(f"发现缺失值: {missing_values.to_dict()}")

        # 转换日期格式 - 修复：使用 df['日期'] 而不是 '日期'
        try:
            df['日期'] = pd.to_datetime(df['日期'])
            logger.info("日期格式转换成功")
        except Exception as e:
            logger.error(f"日期格式转换失败: {str(e)}")
            raise

        # 数据验证：检查数值列是否为正数
        numeric_columns = ['销售额', '销量', '成本']
        for col in numeric_columns:
            # 检查是否存在负值
            if (df[col] < 0).any():
                negative_count = (df[col] < 0).sum()
                logger.warning(f"列 '{col}' 中存在 {negative_count} 个负值")
                # 将负值替换为0或进行其他处理
                df[col] = df[col].clip(lower=0)
            
            # 检查是否存在零值（对于销量和销售额来说，零值可能是异常的）
            if (df[col] == 0).any():
                zero_count = (df[col] == 0).sum()
                logger.warning(f"列 '{col}' 中存在 {zero_count} 个零值")

        # 计算利润和利润率 - 添加除零保护
        df['利润'] = df['销售额'] - df['成本']
        
        # 使用 numpy 的 where 函数处理除零情况
        df['利润率'] = np.where(
            df['销售额'] != 0,  # 条件：销售额不为零
            (df['利润'] / df['销售额']) * 100,  # 条件为真时计算利润率
            0  # 条件为假时（销售额为零），利润率设为0
        )
        
        # 记录利润率异常值
        abnormal_profit_rate = df[(df['利润率'] < -100) | (df['利润率'] > 100)]
        if not abnormal_profit_rate.empty:
            logger.warning(f"发现 {len(abnormal_profit_rate)} 条利润率异常的数据（<-100% 或 >100%）")

        print("\n清洗后的数据:")
        print(df)
        print()

        # 3. 核心分析
        print("=" * 60)
        print("3. 核心统计分析")
        print("=" * 60)

        # 总体统计
        print("\n总体统计信息:")
        print(df[['销售额', '销量', '成本', '利润']].describe())

        # 按产品类别汇总
        category_stats = df.groupby('产品类别').agg({
            '销售额': ['sum', 'mean', 'max'],
            '销量': ['sum', 'mean', 'max'],
            '利润': ['sum', 'mean', 'max'],
            '利润率': 'mean'
        }).round(2)

        print("\n按产品类别汇总统计:")
        print(category_stats)

        # 相关性分析
        correlation = df[['销售额', '销量', '成本', '利润']].corr().round(2)
        print("\n数值型变量相关性分析:")
        print(correlation)

        # 核心结论
        print("\n" + "=" * 60)
        print("4. 核心结论")
        print("=" * 60)

        total_sales = df['销售额'].sum()
        total_profit = df['利润'].sum()
        avg_profit_rate = df['利润率'].mean().round(2)

        print(f"\n总销售额: {total_sales:,.2f} 元")
        print(f"总利润: {total_profit:,.2f} 元")
        print(f"平均利润率: {avg_profit_rate:.2f}%")

        # 找出表现最好的产品类别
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
        try:
            fig1, ax1 = plt.subplots(figsize=(12, 6))
            category_data = df.groupby('产品类别')[['销售额', '利润']].sum()

            x = range(len(category_data))
            width = 0.35

            bars1 = ax1.bar([i - width/2 for i in x], category_data['销售额'], width, label='销售额', color='#4A90E2', alpha=0.8)
            bars2 = ax1.bar([i + width/2 for i in x], category_data['利润'], width, label='利润', color='#50C878', alpha=0.8)

            ax1.set_xlabel('产品类别', fontsize=12)
            ax1.set_ylabel('金额 (元)', fontsize=12)
            ax1.set_title('各产品类别销售额与利润对比', fontsize=14, fontweight='bold')
            ax1.set_xticks(x)
            ax1.set_xticklabels(category_data.index, fontsize=11)
            ax1.legend(fontsize=11)
            ax1.grid(axis='y', alpha=0.3)

            # 添加数值标签
            def add_labels(bars):
                for bar in bars:
                    height = bar.get_height()
                    ax1.annotate(f'{int(height):,}',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3),
                                textcoords="offset points",
                                ha='center', va='bottom', fontsize=10)

            add_labels(bars1)
            add_labels(bars2)

            plt.tight_layout()
            plt.savefig('category_sales_profit.png', dpi=300, bbox_inches='tight')
            print("已保存图表: category_sales_profit.png")
            logger.info("图表1已成功保存")
        except Exception as e:
            logger.error(f"保存图表1失败: {str(e)}")

        # 图表2: 每日销售额趋势（折线图）
        try:
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            daily_sales = df.groupby('日期')['销售额'].sum()

            ax2.plot(daily_sales.index, daily_sales.values, marker='o', linewidth=2, markersize=8, color='#E74C3C')
            ax2.fill_between(daily_sales.index, daily_sales.values, alpha=0.2, color='#E74C3C')

            ax2.set_xlabel('日期', fontsize=12)
            ax2.set_ylabel('销售额 (元)', fontsize=12)
            ax2.set_title('每日销售额趋势图', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)

            # 添加数值标签
            for i, v in enumerate(daily_sales.values):
                ax2.annotate(f'{v:,}', 
                            (daily_sales.index[i], v), 
                            textcoords="offset points", 
                            xytext=(0,10), 
                            ha='center',
                            fontsize=9)

            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('daily_sales_trend.png', dpi=300, bbox_inches='tight')
            print("已保存图表: daily_sales_trend.png")
            logger.info("图表2已成功保存")
        except Exception as e:
            logger.error(f"保存图表2失败: {str(e)}")

        # 图表3: 销量分布饼图
        try:
            fig3, ax3 = plt.subplots(figsize=(10, 8))
            category_vol = df.groupby('产品类别')['销量'].sum()

            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
            wedges, texts, autotexts = ax3.pie(category_vol.values, 
                                           labels=category_vol.index, 
                                           autopct='%1.1f%%',
                                           colors=colors,
                                           startangle=90,
                                           textprops={'fontsize': 12})

            ax3.set_title('各产品类别销量占比', fontsize=14, fontweight='bold')

            # 美化百分比标签
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                autotext.set_fontsize(11)

            plt.tight_layout()
            plt.savefig('sales_volume_pie.png', dpi=300, bbox_inches='tight')
            print("已保存图表: sales_volume_pie.png")
            logger.info("图表3已成功保存")
        except Exception as e:
            logger.error(f"保存图表3失败: {str(e)}")

        print("\n所有图表已生成并保存！")
        print("\n" + "=" * 60)
        print("分析完成！")
        print("=" * 60)
        logger.info("数据分析流程成功完成")

        plt.show()

    except Exception as e:
        logger.error(f"程序执行过程中发生错误: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
