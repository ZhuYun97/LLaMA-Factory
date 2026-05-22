import json
import re
from typing import Dict, Any, List, Optional, Tuple
from urllib.parse import urlparse
from datetime import datetime

class DataValidator:
    """专用数据验证器"""
    
    def __init__(self):
        self.required_top_fields = ['target', 'source', 'meta_info']
        self.required_meta_fields = ['source', 'confidence', 'relationship', 'evidence', 'exists']
        
    def validate_line(self, line: str, line_num: int) -> Dict[str, Any]:
        """验证单行数据"""
        result = {
            'line_num': line_num,
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # 1. 验证JSON格式
        try:
            data = json.loads(line.strip())
        except json.JSONDecodeError as e:
            result['is_valid'] = False
            result['errors'].append(f"JSON解析错误: {e.msg} (位置: {e.pos})")
            return result
        
        # 2. 验证必需字段
        missing_fields = set(self.required_top_fields) - set(data.keys())
        if missing_fields:
            result['is_valid'] = False
            result['errors'].append(f"缺少必需字段: {missing_fields}")
        
        # 3. 验证字段类型
        if 'target' in data and not isinstance(data['target'], str):
            result['is_valid'] = False
            result['errors'].append(f"target字段类型错误: 应为str, 实际为{type(data['target'])}")
        
        if 'source' in data and not isinstance(data['source'], str):
            result['is_valid'] = False
            result['errors'].append(f"source字段类型错误: 应为str, 实际为{type(data['source'])}")
        
        # 4. 验证target格式 (organization/name 格式)
        if 'target' in data and isinstance(data['target'], str):
            target_error = self._validate_target_format(data['target'])
            if target_error:
                result['warnings'].append(target_error)
        
        # 5. 验证source格式 (可能包含来源说明)
        if 'source' in data and isinstance(data['source'], str):
            source_error = self._validate_source_format(data['source'])
            if source_error:
                result['warnings'].append(source_error)
        
        # 6. 验证meta_info
        if 'meta_info' in data:
            meta_result = self._validate_meta_info(data['meta_info'])
            if not meta_result['is_valid']:
                result['is_valid'] = False
                result['errors'].extend([f"meta_info: {err}" for err in meta_result['errors']])
            result['warnings'].extend([f"meta_info: {warn}" for warn in meta_result['warnings']])
        
        return result
    
    def _validate_target_format(self, target: str) -> Optional[str]:
        """验证target字段格式"""
        # 检查是否为 "组织/名称" 格式
        if '/' not in target:
            return f"target格式可能不规范: 缺少 '/' 分隔符 - {target}"
        
        parts = target.split('/')
        if len(parts) != 2:
            return f"target格式可能不规范: 应包含组织/名称两部分 - {target}"
        
        # 检查名称中是否包含特殊字符
        if any(char in target for char in '<>:"|?*'):
            return f"target包含特殊字符: {target}"
        
        return None
    
    def _validate_source_format(self, source: str) -> Optional[str]:
        """验证source字段格式"""
        # 检查是否包含括号说明
        if '(' in source and ')' not in source:
            return f"source括号不匹配: {source}"
        
        # 检查是否包含常见来源关键词
        keywords = ['dataset', 'Kaggle', 'HuggingFace', 'GitHub', '论文', '研究']
        has_keyword = any(keyword in source for keyword in keywords)
        if not has_keyword:
            return f"source可能缺少标准来源说明: {source}"
        
        return None
    
    def _validate_meta_info(self, meta_info: Any) -> Dict[str, Any]:
        """验证meta_info字段"""
        result = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # 检查meta_info类型
        if isinstance(meta_info, str):
            # 尝试解析字符串形式的JSON
            try:
                meta_data = json.loads(meta_info)
            except json.JSONDecodeError as e:
                result['is_valid'] = False
                result['errors'].append(f"meta_info JSON解析失败: {e.msg}")
                return result
        elif isinstance(meta_info, dict):
            meta_data = meta_info
        else:
            result['is_valid'] = False
            result['errors'].append(f"meta_info类型错误: 应为str或dict, 实际为{type(meta_info)}")
            return result
        
        # 验证meta_info必需字段
        missing_meta_fields = set(self.required_meta_fields) - set(meta_data.keys())
        if missing_meta_fields:
            result['is_valid'] = False
            result['errors'].append(f"meta_info缺少字段: {missing_meta_fields}")
        
        # 验证字段类型
        if 'confidence' in meta_data:
            if not isinstance(meta_data['confidence'], (int, float)):
                result['is_valid'] = False
                result['errors'].append(f"confidence类型错误: 应为数字, 实际为{type(meta_data['confidence'])}")
            elif not 0 <= meta_data['confidence'] <= 1:
                result['warnings'].append(f"confidence值超出常规范围: {meta_data['confidence']}")
        
        if 'relationship' in meta_data and not isinstance(meta_data['relationship'], str):
            result['is_valid'] = False
            result['errors'].append(f"relationship类型错误: 应为str, 实际为{type(meta_data['relationship'])}")
        
        if 'evidence' in meta_data:
            if not isinstance(meta_data['evidence'], str):
                result['is_valid'] = False
                result['errors'].append(f"evidence类型错误: 应为str, 实际为{type(meta_data['evidence'])}")
            else:
                # 检查evidence中是否包含URL
                urls = re.findall(r'https?://[^\s)\]]+', meta_data['evidence'])
                if not urls:
                    result['warnings'].append("evidence中未找到有效URL链接")
                else:
                    # 验证URL格式
                    for url in urls:
                        try:
                            result_url = urlparse(url)
                            if not all([result_url.scheme, result_url.netloc]):
                                result['warnings'].append(f"evidence中的URL可能不完整: {url}")
                        except:
                            result['warnings'].append(f"evidence中包含无效URL: {url}")
        
        if 'exists' in meta_data and not isinstance(meta_data['exists'], bool):
            result['is_valid'] = False
            result['errors'].append(f"exists类型错误: 应为bool, 实际为{type(meta_data['exists'])}")
        
        return result
    
    def validate_file(self, file_path: str, verbose: bool = False) -> Dict[str, Any]:
        """验证整个文件"""
        results = {
            'total_lines': 0,
            'valid_lines': 0,
            'error_lines': 0,
            'warnings_count': 0,
            'line_results': [],
            'summary': {}
        }
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    results['total_lines'] += 1
                    
                    line = line.strip()
                    if not line:  # 跳过空行
                        continue
                    
                    # 验证当前行
                    line_result = self.validate_line(line, line_num)
                    results['line_results'].append(line_result)
                    
                    if line_result['is_valid']:
                        results['valid_lines'] += 1
                    else:
                        results['error_lines'] += 1
                    
                    results['warnings_count'] += len(line_result['warnings'])
                    
                    # 详细输出
                    if verbose or not line_result['is_valid']:
                        status = "✓" if line_result['is_valid'] else "✗"
                        print(f"第 {line_num} 行: {status}")
                        if not line_result['is_valid']:
                            for err in line_result['errors']:
                                print(f"  错误: {err}")
                        if line_result['warnings']:
                            for warn in line_result['warnings']:
                                print(f"  警告: {warn}")
            
            # 生成统计摘要
            if results['total_lines'] > 0:
                valid_percent = (results['valid_lines'] / results['total_lines']) * 100
                results['summary'] = {
                    'valid_percentage': f"{valid_percent:.1f}%",
                    'avg_warnings_per_line': f"{results['warnings_count'] / results['total_lines']:.1f}" if results['total_lines'] > 0 else "0"
                }
                
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def print_report(self, results: Dict[str, Any]):
        """打印验证报告"""
        print("\n" + "="*60)
        print("数据格式验证报告")
        print("="*60)
        
        if 'error' in results:
            print(f"❌ 文件读取错误: {results['error']}")
            return
        
        print(f"📊 统计信息:")
        print(f"  总行数: {results['total_lines']}")
        print(f"  有效行: {results['valid_lines']}")
        print(f"  错误行: {results['error_lines']}")
        print(f"  警告数: {results['warnings_count']}")
        
        if 'summary' in results:
            print(f"  有效比例: {results['summary']['valid_percentage']}")
            print(f"  平均警告数/行: {results['summary']['avg_warnings_per_line']}")
        
        if results['error_lines'] > 0:
            print(f"\n📝 错误详情:")
            for line_result in results['line_results']:
                if not line_result['is_valid']:
                    print(f"  第 {line_result['line_num']} 行:")
                    for err in line_result['errors']:
                        print(f"    - {err}")
        
        print("\n" + "="*60)
        if results['error_lines'] == 0:
            if results['warnings_count'] == 0:
                print("🎉 完美！所有数据格式完全正确，无任何警告！")
            else:
                print("✅ 所有数据格式正确，但有警告（建议检查）")
        else:
            print(f"❌ 发现格式错误，需要修复 {results['error_lines']} 行数据")

# 使用示例
if __name__ == "__main__":
    validator = DataValidator()
    
    # 验证文件
    results = validator.validate_file("/mnt/dhwfile/raise/user/zhuyun/LLaMA-Factory/552-682.jsonl", verbose=True)
    
    # 打印详细报告
    validator.print_report(results)