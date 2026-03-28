#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
销售数据分析工具
功能：读取销售数据，进行数据清洗、统计分析和可视化展示
修复内容：
1. 添加全面的异常处理机制
2. 修复脏数据问题（除以零、异常值）
3. 解决中文乱码问题
4. 优化代码结构，模块化设计
5. 处理非图形环境显示问题
6. 添加详细的注释说明
"""

import pandas as pd
import matplotlib.pyplot as plt
import io
import os
import logging

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('debug.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 全局配置
CONFIG = {
    'font_families': ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans'],
    'save_dpi': 300,
    'figure_size': (12, 6),
    'pie_figure_size': (10, 8)
}

def setup_chinese_font():
    """
    配置中文显示，解决中文乱码问题
    多字体 fallback 机制，提高兼容性
    """
    try:
        # 尝试多种中文字体，提高跨平台兼容性
        for font in CONFIG['font_families']:
            try:
                plt.rcParams['font.sans-serif'] = [font]
                plt.rcParams['axes.unicode_minus'] = False
                # 测试字体是否可用
                fig, ax = plt.subplots()
                ax.text(0.5, 0.5, '测试中文')
                plt.close(fig)
                logger.info(f"成功设置字体: {font}")
                return True
            except Exception:
                continue
        logger.warning("未找到合适的中文字体，可能会出现中文乱码")
        return False
    except Exception as e:
        logger.error(f"设置中文字体失败: {str(e)}", exc_info=True)
        return False

def load_sales_data():
    """
    加载销售数据
    支持从字符串、文件或数据库读取
    添加数据读取异常处理
    
    Returns:
        pd.DataFrame: 销售数据DataFrame
        None: 读取失败时返回None
    """
    logger.info("开始读取销售数据")
    
    # 示例数据（实际项目中可以从文件或数据库读取）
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
    
    try:
        # 从字符串读取数据
        df = pd.read_csv(io.StringIO(data_str))
        
        # 验证数据完整性
        required_columns = ['日期', '产品类别', '销售额', '销量', '成本']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            logger.error(f"数据缺失必要列: {missing_columns}")
            return None
            
        logger.info(f"成功读取 {len(df)} 条销售记录")
        return df
        
    except pd.errors.EmptyDataError:
        logger.error("数据为空，无法读取")
        return None
    except pd.errors.ParserError as e:
        logger.error(f"数据格式解析错误: {str(e)}")
        return None
    except Exception as e:
        logger.error(f"读取数据时发生未知错误: {str(e)}", exc_info=True)
        return None

def clean_sales_data(df):
    """
    清洗销售数据
    处理内容：
    1. 缺失值处理
    2. 数据类型转换
    3. 异常值检测和处理
    4. 计算衍生指标（利润、利润率）
    
    Args:
        df (pd.DataFrame): 原始销售数据
        
    Returns:
        pd.DataFrame: 清洗后的销售数据
        None: 清洗失败时返回None
    """
    logger.info("开始数据清洗")
    
    if df is None or df.empty:
        logger.error("输入数据为空，无法清洗")
        return None
    
    try:
        # 1. 缺失值处理
        missing_values = df.isnull().sum()
        if missing_values.any():
            logger.warning(f"发现缺失值: {missing_values}")
            # 数值型列用中位数填充，分类列用众数填充
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode()[0])
        
        # 2. 数据类型转换
        # 转换日期格式（添加异常处理）
        df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
        # 移除无效日期的行
        invalid_dates = df['日期'].isnull().sum()
        if invalid_dates > 0:
            logger.warning(f"发现 {invalid_dates} 条无效日期记录，已移除")
            df = df.dropna(subset=['日期'])
        
        # 转换数值型列（处理可能的非数值数据）
        numeric_columns = ['销售额', '销量', '成本']
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # 3. 异常值检测和处理
        # 使用IQR方法检测异常值
        Q1 = df[numeric_columns].quantile(0.25)
        Q3 = df[numeric_columns].quantile(0.75)
        IQR = Q3 - Q1
        
        # 检测异常值
        outlier_mask = ((df[numeric_columns] < (Q1 - 1.5 * IQR)) | 
                       (df[numeric_columns] > (Q3 + 1.5 * IQR))).any(axis=1)
        outliers = df[outlier_mask]
        
        if not outliers.empty:
            logger.warning(f"发现 {len(outliers)} 条异常值记录")
            logger.warning(f"异常值详情: {outliers.to_string()}")
            # 对异常值进行截断处理（保留在合理范围内）
            df[numeric_columns] = df[numeric_columns].clip(
                lower=Q1 - 1.5 * IQR,
                upper=Q3 + 1.5 * IQR,
                axis=1
            )
        
        # 4. 计算衍生指标
        # 计算利润
        df['利润'] = df['销售额'] - df['成本']
        
        # 计算利润率（处理除以零的情况）
        df['利润率'] = df.apply(
            lambda row: (row['利润'] / row['销售额']) * 100 
            if row['销售额'] != 0 else 0,
            axis=1
        )
        
        # 限制利润率在合理范围内（-100% 到 200%）
        df['利润率'] = df['利润率'].clip(lower=-100, upper=200)
        
        logger.info(f"数据清洗完成，剩余 {len(df)} 条有效记录")
        return df
        
    except Exception as e:
        logger.error(f"数据清洗失败: {str(e)}", exc_info=True)
        return None

def analyze_sales_data(df):
    """
    进行销售数据的核心统计分析
    
    Args:
        df (pd.DataFrame): 清洗后的销售数据
        
    Returns:
        dict: 包含各项分析结果的字典
        None: 分析失败时返回None
    """
    logger.info("开始核心统计分析")
    
    if df is None or df.empty:
        logger.error("输入数据为空，无法分析")
        return None
    
    try:
        analysis_results = {}
        
        # 1. 总体统计信息
        analysis_results['总体统计'] = df[['销售额', '销量', '成本', '利润']].describe()
        
        # 2. 按产品类别汇总
        analysis_results['类别汇总'] = df.groupby('产品类别').agg({
            '销售额': ['sum', 'mean', 'max'],
            '销量': ['sum', 'mean', 'max'],
            '利润': ['sum', 'mean', 'max'],
            '利润率': 'mean'
        }).round(2)
        
        # 3. 相关性分析
        analysis_results['相关性分析'] = df[['销售额', '销量', '成本', '利润']].corr().round(2)
        
        # 4. 核心结论指标
        analysis_results['核心指标'] = {
            '总销售额': df['销售额'].sum(),
            '总利润': df['利润'].sum(),
            '平均利润率': df['利润率'].mean().round(2),
            '利润最高类别': df.groupby('产品类别')['利润'].sum().idxmax(),
            '最高类别利润': df.groupby('产品类别')['利润'].sum().max(),
            '销量最高类别': df.groupby('产品类别')['销量'].sum().idxmax(),
            '最高类别销量': df.groupby('产品类别')['销量'].sum().max()
        }
        
        logger.info("核心统计分析完成")
        return analysis_results
        
    except Exception as e:
        logger.error(f"统计分析失败: {str(e)}", exc_info=True)
        return None

def add_bar_labels(ax, bars):
    """
    为柱状图添加数值标签
    
    Args:
        ax (matplotlib.axes.Axes): 图表轴对象
        bars (matplotlib.container.BarContainer): 柱状图容器
    """
    try:
        for bar in bars:
            height = bar.get_height()
            if height > 0:  # 只对正值添加标签
                ax.annotate(f'{int(height):,}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),  # 3 points vertical offset
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=10)
    except Exception as e:
        logger.error(f"添加柱状图标签失败: {str(e)}")

def create_category_chart(df):
    """
    创建各产品类别销售额与利润对比图
    
    Args:
        df (pd.DataFrame): 清洗后的销售数据
        
    Returns:
        bool: 创建成功返回True，失败返回False
    """
    logger.info("创建各产品类别销售额与利润对比图")
    
    try:
        if df is None or df.empty:
            logger.error("输入数据为空，无法创建图表")
            return False
        
        category_data = df.groupby('产品类别')[['销售额', '利润']].sum()
        
        if category_data.empty:
            logger.warning("无数据可用于类别对比图")
            return False
            
        fig, ax = plt.subplots(figsize=CONFIG['figure_size'])
        
        x = range(len(category_data))
        width = 0.35
        
        # 绘制柱状图
        bars_sales = ax.bar([i - width/2 for i in x], category_data['销售额'], 
                           width, label='销售额', color='#4A90E2', alpha=0.8)
        bars_profit = ax.bar([i + width/2 for i in x], category_data['利润'], 
                            width, label='利润', color='#50C878', alpha=0.8)
        
        # 设置图表属性
        ax.set_xlabel('产品类别', fontsize=12)
        ax.set_ylabel('金额 (元)', fontsize=12)
        ax.set_title('各产品类别销售额与利润对比', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(category_data.index, fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        add_bar_labels(ax, bars_sales)
        add_bar_labels(ax, bars_profit)
        
        plt.tight_layout()
        plt.savefig('category_sales_profit.png', dpi=CONFIG['save_dpi'], 
                   bbox_inches='tight')
        plt.close(fig)
        
        logger.info("已保存图表: category_sales_profit.png")
        return True
        
    except Exception as e:
        logger.error(f"创建类别对比图失败: {str(e)}", exc_info=True)
        plt.close('all')  # 确保关闭所有图形
        return False

def create_daily_trend_chart(df):
    """
    创建每日销售额趋势图
    
    Args:
        df (pd.DataFrame): 清洗后的销售数据
        
    Returns:
        bool: 创建成功返回True，失败返回False
    """
    logger.info("创建每日销售额趋势图")
    
    try:
        if df is None or df.empty:
            logger.error("输入数据为空，无法创建图表")
            return False
        
        daily_sales = df.groupby('日期')['销售额'].sum()
        
        if daily_sales.empty:
            logger.warning("无数据可用于趋势图")
            return False
            
        fig, ax = plt.subplots(figsize=CONFIG['figure_size'])
        
        # 绘制折线图
        ax.plot(daily_sales.index, daily_sales.values, 
               marker='o', linewidth=2, markersize=8, color='#E74C3C')
        ax.fill_between(daily_sales.index, daily_sales.values, 
                       alpha=0.2, color='#E74C3C')
        
        # 设置图表属性
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('销售额 (元)', fontsize=12)
        ax.set_title('每日销售额趋势图', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, v in enumerate(daily_sales.values):
            if v > 0:
                ax.annotate(f'{v:,}', 
                           (daily_sales.index[i], v), 
                           textcoords="offset points", 
                           xytext=(0, 10), 
                           ha='center',
                           fontsize=9)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('daily_sales_trend.png', dpi=CONFIG['save_dpi'], 
                   bbox_inches='tight')
        plt.close(fig)
        
        logger.info("已保存图表: daily_sales_trend.png")
        return True
        
    except Exception as e:
        logger.error(f"创建趋势图失败: {str(e)}", exc_info=True)
        plt.close('all')  # 确保关闭所有图形
        return False

def create_pie_chart(df):
    """
    创建销量分布饼图
    
    Args:
        df (pd.DataFrame): 清洗后的销售数据
        
    Returns:
        bool: 创建成功返回True，失败返回False
    """
    logger.info("创建销量分布饼图")
    
    try:
        if df is None or df.empty:
            logger.error("输入数据为空，无法创建图表")
            return False
        
        category_vol = df.groupby('产品类别')['销量'].sum()
        
        if category_vol.empty:
            logger.warning("无数据可用于饼图")
            return False
            
        fig, ax = plt.subplots(figsize=CONFIG['pie_figure_size'])
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        
        # 绘制饼图
        wedges, texts, autotexts = ax.pie(
            category_vol.values, 
            labels=category_vol.index, 
            autopct='%1.1f%%',
            colors=colors[:len(category_vol)],
            startangle=90,
            textprops={'fontsize': 12}
        )
        
        # 设置标题
        ax.set_title('各产品类别销量占比', fontsize=14, fontweight='bold')
        
        # 美化百分比标签
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(11)
        
        plt.tight_layout()
        plt.savefig('sales_volume_pie.png', dpi=CONFIG['save_dpi'], 
                   bbox_inches='tight')
        plt.close(fig)
        
        logger.info("已保存图表: sales_volume_pie.png")
        return True
        
    except Exception as e:
        logger.error(f"创建饼图失败: {str(e)}", exc_info=True)
        plt.close('all')  # 确保关闭所有图形
        return False

def print_analysis_results(df, analysis_results):
    """
    打印分析结果
    
    Args:
        df (pd.DataFrame): 清洗后的销售数据
        analysis_results (dict): 分析结果字典
    """
    if not analysis_results:
        logger.error("无分析结果可打印")
        return
    
    try:
        print("\n" + "=" * 60)
        print("销售数据分析报告")
        print("=" * 60)
        
        print("\n1. 数据概览:")
        print(df.head())
        
        print("\n2. 总体统计信息:")
        print(analysis_results['总体统计'])
        
        print("\n3. 按产品类别汇总统计:")
        print(analysis_results['类别汇总'])
        
        print("\n4. 数值型变量相关性分析:")
        print(analysis_results['相关性分析'])
        
        print("\n5. 核心结论:")
        core = analysis_results['核心指标']
        print(f"\n总销售额: {core['总销售额']:,.2f} 元")
        print(f"总利润: {core['总利润']:,.2f} 元")
        print(f"平均利润率: {core['平均利润率']:.2f}%")
        
        print(f"\n利润最高的产品类别: {core['利润最高类别']} (总利润: {core['最高类别利润']:,.2f} 元)")
        print(f"销量最高的产品类别: {core['销量最高类别']} (总销量: {core['最高类别销量']:,} 件)")
        
    except Exception as e:
        logger.error(f"打印分析结果失败: {str(e)}", exc_info=True)

def main():
    """
    主函数 - 执行完整的数据分析流程
    """
    logger.info("=" * 60)
    logger.info("销售数据分析工具启动")
    logger.info("=" * 60)
    
    try:
        # 1. 设置中文字体
        setup_chinese_font()
        
        # 2. 加载数据
        df_raw = load_sales_data()
        if df_raw is None:
            logger.error("数据加载失败，程序终止")
            return
        
        # 3. 清洗数据
        df_clean = clean_sales_data(df_raw)
        if df_clean is None:
            logger.error("数据清洗失败，程序终止")
            return
        
        # 4. 统计分析
        analysis_results = analyze_sales_data(df_clean)
        if analysis_results is None:
            logger.error("统计分析失败，程序终止")
            return
        
        # 5. 打印分析结果
        print_analysis_results(df_clean, analysis_results)
        
        # 6. 生成可视化图表
        print("\n" + "=" * 60)
        print("生成可视化图表")
        print("=" * 60)
        
        create_category_chart(df_clean)
        create_daily_trend_chart(df_clean)
        create_pie_chart(df_clean)
        
        # 检查是否在图形环境中运行
        if os.environ.get('DISPLAY') or os.name == 'nt':
            try:
                plt.show()
            except Exception as e:
                logger.warning(f"无法显示图表（可能在非图形环境中运行）: {str(e)}")
        else:
            logger.info("非图形环境，跳过图表显示")
        
        logger.info("\n" + "=" * 60)
        logger.info("分析完成！所有图表已生成并保存")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"程序执行失败: {str(e)}", exc_info=True)
        logger.info("程序异常终止")

if __name__ == "__main__":
    main()
