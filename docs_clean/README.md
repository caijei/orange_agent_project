# 文档整理结果

- 源文件目录: `docs`
- 成功生成 Markdown: `73` 个
- 输出目录: `docs_clean/markdown`
- 合并总文件: `docs_clean/orange_knowledge_base.md`
- 补充说明: 其中 9 个扫描版 PDF 已通过 OCR 转成结构化 Markdown

## 说明

- 常规可提取 PDF 和 docx 走文本抽取 + 清洗
- 扫描版 PDF 在无文本层时走 OCR 回退
- 汇总脚本: `tools/build_structured_markdown.py`
