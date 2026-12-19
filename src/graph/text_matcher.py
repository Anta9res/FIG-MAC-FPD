#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSV精确文本匹配与清理脚本
用于在papers.csv中精确匹配特定文本并删除对应的论文行
"""

import pandas as pd
import csv
import os
import shutil
from datetime import datetime
from typing import List, Dict, Tuple, Optional

class TextMatcher:
    """CSV文本匹配和清理工具"""
    
    def __init__(self, csv_file_path: str):
        """
        初始化文本匹配器
        
        Args:
            csv_file_path: CSV文件路径
        """
        self.csv_file_path = csv_file_path
        self.backup_file_path = ""
        self.cleaned_file_path = ""
        self.matched_papers = []
        self.total_rows = 0
        self.deleted_count = 0
        
    def find_text_in_csv(self, target_text: str) -> List[Dict]:
        """
        在CSV文件中搜索特定文本
        
        Args:
            target_text: 要搜索的目标文本
            
        Returns:
            匹配到的论文信息列表
        """
        print(f"开始在CSV文件中搜索目标文本...")
        print(f"文件路径: {self.csv_file_path}")
        print(f"目标文本长度: {len(target_text)} 字符")
        print("=" * 80)
        
        matched_papers = []
        
        try:
            # 使用pandas读取CSV文件
            print("正在读取CSV文件...")
            df = pd.read_csv(self.csv_file_path, dtype=str, keep_default_na=False)
            self.total_rows = len(df)
            print(f"成功读取 {self.total_rows} 行数据")
            print(f"字段数量: {len(df.columns)}")
            
            # 显示前几个字段名
            print("字段列表:")
            for i, col in enumerate(df.columns[:10]):
                print(f"  {i+1}. {col}")
            if len(df.columns) > 10:
                print(f"  ... 还有 {len(df.columns)-10} 个字段")
            print()
            
            # 逐行搜索目标文本
            print("开始逐行搜索...")
            for index, row in df.iterrows():
                row_number = index + 2  # +2 因为pandas从0开始，且要考虑表头行
                
                # 在所有字段中搜索目标文本
                matched_fields = []
                for col_name in df.columns:
                    cell_value = str(row[col_name]) if pd.notna(row[col_name]) else ""
                    if target_text in cell_value:
                        matched_fields.append({
                            'field_name': col_name,
                            'field_value': cell_value[:200] + '...' if len(cell_value) > 200 else cell_value
                        })
                
                # 如果找到匹配
                if matched_fields:
                    paper_info = {
                        'row_number': row_number,
                        'pandas_index': index,
                        'matched_fields': matched_fields,
                        'doi': str(row.get('doi', 'N/A')),
                        'title': str(row.get('title', 'N/A'))[:100] + '...' if len(str(row.get('title', ''))) > 100 else str(row.get('title', 'N/A')),
                        'authors': str(row.get('authors', 'N/A'))[:100] + '...' if len(str(row.get('authors', ''))) > 100 else str(row.get('authors', 'N/A')),
                        'year': str(row.get('year', 'N/A')),
                        'conference': str(row.get('conference', 'N/A')),
                        'venue': str(row.get('venue', 'N/A')),
                        'citationcount': str(row.get('citationcount', 'N/A')),
                        'abstract': str(row.get('abstract', 'N/A'))[:200] + '...' if len(str(row.get('abstract', ''))) > 200 else str(row.get('abstract', 'N/A')),
                        'full_row_data': row.to_dict()  # 保存完整行数据用于删除
                    }
                    matched_papers.append(paper_info)
                    
                    print(f"✅ 找到匹配! 第 {row_number} 行")
                    print(f"   DOI: {paper_info['doi']}")
                    print(f"   标题: {paper_info['title']}")
                    print(f"   匹配字段数: {len(matched_fields)}")
                    for field in matched_fields:
                        print(f"     - {field['field_name']}: {field['field_value'][:100]}...")
                    print()
                
                # 每处理1000行显示进度
                if row_number % 1000 == 0:
                    print(f"已处理 {row_number} 行...")
                    
        except Exception as e:
            print(f"❌ 搜索过程中发生错误: {e}")
            return []
            
        self.matched_papers = matched_papers
        
        print("=" * 80)
        print("搜索完成!")
        print(f"总行数: {self.total_rows}")
        print(f"匹配到的论文数量: {len(matched_papers)}")
        
        return matched_papers
    
    def display_matched_papers(self, papers: List[Dict]) -> None:
        """
        详细显示匹配到的论文信息
        
        Args:
            papers: 匹配到的论文列表
        """
        if not papers:
            print("❌ 没有找到匹配的论文")
            return
            
        print("\n" + "=" * 80)
        print("📋 匹配到的论文详细信息:")
        print("=" * 80)
        
        for i, paper in enumerate(papers, 1):
            print(f"\n📄 论文 {i}:")
            print(f"   行号: {paper['row_number']}")
            print(f"   DOI: {paper['doi']}")
            print(f"   标题: {paper['title']}")
            print(f"   作者: {paper['authors']}")
            print(f"   年份: {paper['year']}")
            print(f"   会议: {paper['conference']}")
            print(f"   场所: {paper['venue']}")
            print(f"   引用数: {paper['citationcount']}")
            print(f"   摘要: {paper['abstract']}")
            
            print(f"\n   🎯 匹配的字段 ({len(paper['matched_fields'])} 个):")
            for j, field in enumerate(paper['matched_fields'], 1):
                print(f"     {j}. {field['field_name']}:")
                print(f"        {field['field_value']}")
            print("-" * 80)
    
    def create_backup(self) -> bool:
        """
        创建原文件的备份
        
        Returns:
            是否成功创建备份
        """
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_dir = os.path.dirname(self.csv_file_path)
            original_name = os.path.basename(self.csv_file_path)
            name_without_ext = os.path.splitext(original_name)[0]
            
            self.backup_file_path = os.path.join(backup_dir, f"{name_without_ext}_backup_{timestamp}.csv")
            
            print(f"正在创建备份文件...")
            print(f"原文件: {self.csv_file_path}")
            print(f"备份文件: {self.backup_file_path}")
            
            shutil.copy2(self.csv_file_path, self.backup_file_path)
            
            print("✅ 备份创建成功!")
            return True
            
        except Exception as e:
            print(f"❌ 创建备份失败: {e}")
            return False
    
    def delete_matched_papers(self, papers: List[Dict]) -> bool:
        """
        删除匹配的论文并生成新的CSV文件
        
        Args:
            papers: 要删除的论文列表
            
        Returns:
            是否成功删除
        """
        if not papers:
            print("❌ 没有要删除的论文")
            return False
            
        try:
            print(f"\n开始删除 {len(papers)} 篇匹配的论文...")
            
            # 读取原始CSV文件
            df = pd.read_csv(self.csv_file_path, dtype=str, keep_default_na=False)
            original_count = len(df)
            
            # 获取要删除的行索引
            indices_to_delete = [paper['pandas_index'] for paper in papers]
            print(f"要删除的行索引: {indices_to_delete}")
            
            # 删除指定行
            df_cleaned = df.drop(indices_to_delete)
            self.deleted_count = len(papers)
            
            # 生成清理后的文件路径
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            original_dir = os.path.dirname(self.csv_file_path)
            original_name = os.path.basename(self.csv_file_path)
            name_without_ext = os.path.splitext(original_name)[0]
            
            self.cleaned_file_path = os.path.join(original_dir, f"{name_without_ext}_cleaned_{timestamp}.csv")
            
            # 保存清理后的文件
            print(f"正在保存清理后的文件: {self.cleaned_file_path}")
            df_cleaned.to_csv(self.cleaned_file_path, index=False, encoding='utf-8')
            
            print("✅ 删除操作完成!")
            print(f"原始行数: {original_count}")
            print(f"删除行数: {self.deleted_count}")
            print(f"剩余行数: {len(df_cleaned)}")
            print(f"清理后文件: {self.cleaned_file_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ 删除操作失败: {e}")
            return False
    
    def generate_report(self) -> None:
        """
        生成处理报告
        """
        print("\n" + "=" * 80)
        print("📊 处理报告")
        print("=" * 80)
        
        print(f"原始文件: {self.csv_file_path}")
        if self.backup_file_path:
            print(f"备份文件: {self.backup_file_path}")
        if self.cleaned_file_path:
            print(f"清理后文件: {self.cleaned_file_path}")
        
        print(f"\n📈 统计信息:")
        print(f"总行数: {self.total_rows}")
        print(f"匹配论文数: {len(self.matched_papers)}")
        print(f"删除论文数: {self.deleted_count}")
        print(f"剩余论文数: {self.total_rows - self.deleted_count}")
        
        if self.matched_papers:
            print(f"\n🗑️ 被删除的论文:")
            for i, paper in enumerate(self.matched_papers, 1):
                print(f"  {i}. DOI: {paper['doi']}")
                print(f"     标题: {paper['title']}")
                print(f"     会议: {paper['conference']} ({paper['year']})")
                print(f"     场所: {paper['venue']}")
                print()

def main():
    """主函数"""
    # 目标文本
    target_text = """Behavioral Cloning (BC) aims at learning a policy that mimics the behavior demonstrated by an expert. The current theoretical understanding of BC is limited to the case of finite actions. In this paper, we study BC with the goal of providing theoretical guarantees on the performance of the imitator policy in the case of continuous actions. We start by deriving a novel bound on the performance gap based on Wasserstein distance, applicable for continuous-action experts, holding under the assumption that the value function is Lipschitz continuous. Since this latter condition is hardy fulfilled in practice, even for Lipschitz Markov Decision Processes and policies, we propose a relaxed setting, proving that value function is always"""
    
    # CSV文件路径
    csv_file_path = r"<LOCAL_WIN_PATH>\Desktop\Neo4j\import\papers.csv"
    
    if not os.path.exists(csv_file_path):
        print(f"❌ 错误: 找不到文件 {csv_file_path}")
        return
    
    # 创建文本匹配器
    matcher = TextMatcher(csv_file_path)
    
    # 搜索目标文本
    matched_papers = matcher.find_text_in_csv(target_text)
    
    # 显示匹配结果
    matcher.display_matched_papers(matched_papers)
    
    if matched_papers:
        # 询问用户是否继续删除
        print(f"\n⚠️  找到 {len(matched_papers)} 篇匹配的论文")
        print("是否继续删除这些论文? (y/n): ", end="")
        
        # 在脚本中自动确认删除（用户已经确认了目标文本）
        confirm = "y"
        print("y")
        
        if confirm.lower() == 'y':
            # 创建备份
            if matcher.create_backup():
                # 删除匹配的论文
                if matcher.delete_matched_papers(matched_papers):
                    # 生成报告
                    matcher.generate_report()
                    print("\n✅ 所有操作完成!")
                else:
                    print("\n❌ 删除操作失败!")
            else:
                print("\n❌ 备份创建失败，取消删除操作!")
        else:
            print("\n取消删除操作")
    else:
        print("\n❌ 没有找到匹配的论文，无需删除")

if __name__ == "__main__":
    main()
