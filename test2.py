import sqlite3
import base64
import io
import os
from PIL import Image
import imagehash
from docx import Document
from datetime import datetime
from openai import OpenAI  # 通义千问VL使用OpenAI兼容接口

# --------------------------
# 【请修改你的配置信息】
# --------------------------
FIRST_BUILD_DB = True   # 首次构建设True，后续识别设False
KB_IMAGE_INFO = [  # 首次构建时填写知识库图片信息
    {
        "path": r"D:\python\project\p1.png",
        "desc":"图1：蛋白质结构和网络结构都对PPI的准确预测至关重要。（a）蛋白质序列通常能提供关于PPI的细节信息，但它也可能导致PPI的预测准确性降低，例如不具备序列相似性的两个蛋白质（SERPINA1、3）可能和同一蛋白质（ELANE）在相同作用界面发生PPI；（b）包含网络结构信息的PPI，将蛋白质区分为不同的社区，社区内的蛋白质之间存在密集的交互，而社区之间通常只有微弱的连结；（c）HIGH-PPI具备双视图层次，顶视图包含网络结构信息，底视图包含蛋白质结构信息。"
    },
    {
        "path": r"D:\python\project\p2.png",
        "desc": "图2：将HIGH-PPI（红色）与四种主流模型 GNN-PPI、PIPR、DrugVQA和RF-PPI对比。（a）PPI预测精确率-召回率曲线；（b）PPI网络扰动下模型鲁棒性测试；（c）分布外场景下模型泛化性测试；（d）各PPI类别下精度测试。"
    },
    {
        "path": r"D:\python\project\p3.png",
        "desc": "图3：蛋白内视图带来增益。（a）引入蛋白质3D信息显著提升预测性能，且在保证输入信息相同的前提下，图结构（Graph）相对循环神经网络（RNN）和卷积神经网络（CNN）具有明显优势；（b）和基线（蓝色点虚线）对比，采用相同的输入信息训练后，图结构数据对蛋白结构误差表现出高容忍度；此外，图结构数据还具备较高的可解释性，例如（c）精确识别蛋白中对接位点和（d）对残基的属性重要性打分。"
    },
    {
        "path": r"D:\python\project\p4.png",
        "desc": "图4：交互作用组学信息的应用。（a）PPI网络节点度（左）和社区属性（右）分别与PPI预测结果F1分数的高相关性；（b）不同链路预测方法的F1分数，有效的链路预测方法都倾向于高度还原PPI网络的结构属性；（c）PPI网络示意图，每个节点的面积代表它的度值，只有两条外部的边连接检测到的两个社区（左），真实计算结果显示其他链路预测方法会产生错误的链路，这可能会破坏社区的划分（中），并且在恢复节点度方面存在缺陷（右）。"
    }
]
DB_PATH = r"D:\python\project\数据库.db"
UNKNOWN_IMAGE_PATH = r"D:\python\project\amino_acid_distribution.png"  # 待识别的陌生图片路径

# 通义千问VL模型配置（使用你的API信息）
CLIENT = OpenAI(
    api_key="sk-e3046c79021a45a89cf464cae271d9b8",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  # 阿里云百炼兼容地址
)
MODEL_NAME = "qwen-vl-max-latest"  # 通义千问VL模型名称


# --------------------------
# 【核心工具函数】
# --------------------------
# 1. 图片转Base64（适配通义千问VL的格式要求）
def image_to_base64(image_path):
    """将本地图片转成通义千问VL要求的Base64 Data URL格式"""
    with Image.open(image_path) as img:
        # 转换为RGB格式避免透明通道问题
        img = img.convert("RGB")
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='PNG')  # 统一用PNG格式
        # 编码并构建Data URL（通义千问VL要求的格式）
        base64_str = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
        return f"data:image/png;base64,{base64_str}"



def build_knowledge_base():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('DROP TABLE IF EXISTS protein_tables')
    cursor.execute('''
                   CREATE TABLE protein_tables
                   (
                       id           INTEGER PRIMARY KEY AUTOINCREMENT,
                       image_name   TEXT NOT NULL,
                       image_base64 TEXT NOT NULL,
                       description  TEXT NOT NULL -- 确保这个字段存在
                   )
                   ''')

    # 插入数据的代码...
    for img_info in KB_IMAGE_INFO:
        img_name = img_info["path"].split("/")[-1]
        img_base64 = image_to_base64(img_info["path"])
        cursor.execute('''
                       INSERT INTO protein_tables (image_name, image_base64, description)
                       VALUES (?, ?, ?)
                       ''', (img_name, img_base64, img_info["desc"]))

    conn.commit()
    conn.close()
    print("✅ 知识库构建完成")


# 3. 相似性检索（从知识库找相似图片）
def search_similar_image():
    # 计算待识别图片的哈希值
    unknown_hash = imagehash.dhash(Image.open(UNKNOWN_IMAGE_PATH))
    print(f"待识别图片哈希值: {unknown_hash}")

    # 连接数据库查找所有知识库图片
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT image_name, description, image_base64 FROM protein_tables")
    kb_imgs = cursor.fetchall()
    conn.close()

    similar_data = None
    min_diff = 999  # 记录最小差异值

    for name, desc, base64_str in kb_imgs:
        # 从Base64字符串还原图片计算哈希值
        img_data = base64.b64decode(base64_str.split(",")[1])  # 去掉data:image/png;base64,前缀
        kb_img = Image.open(io.BytesIO(img_data))
        kb_hash = imagehash.dhash(kb_img)
        diff = abs(unknown_hash - kb_hash)
        print(f"知识库图片「{name}」哈希差异: {diff}")

        # 跟踪最相似的图片
        if diff < min_diff:
            min_diff = diff
            similar_data = {
                "name": name,
                "desc": desc,
                "base64": base64_str,
                "diff": diff,
                "is_similar": diff <= 5  # 差异≤5判定为相似
            }

    return similar_data


# 4. 调用通义千问VL识别图片内容
def qwen_vl_recognize(image_path=None, base64_str=None, is_similar_img=False):
    """
    调用通义千问VL模型识别图片
    支持两种输入方式: 本地图片路径 或 已转换的base64字符串
    """
    # 确保有图片输入
    if not image_path and not base64_str:
        return "错误: 未提供图片"

    # 获取图片的Base64格式
    if image_path:
        img_base64 = image_to_base64(image_path)
    else:
        img_base64 = base64_str

    # 构建识别提示词
    prompt = f"""
    请详细识别这张{'知识库参考' if is_similar_img else '待分析'}蛋白质序列检测表格，内容需包含：
    1. 表格基本信息：标题、列名、数据类型（如序列ID、氨基酸序列、检测值等）；
    2. 核心数据：关键序列信息、数值范围、特殊标记的内容；
    3. 生物学意义：分析表格可能的研究目的、数据反映的蛋白质特征。
    """

    try:
        # 调用通义千问VL模型
        completion = CLIENT.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": img_base64}
                    ]
                }
            ]
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"识别错误: {str(e)}"


# 5. 调用通义千问VL生成完整报告
def qwen_vl_generate_report(similar_data, unknown_recog, similar_recog=None):
    # 构建报告生成提示词
    report_prompt = f"""
    基于以下素材，生成一篇专业的蛋白质序列检测表格分析报告，要求：
    1. 结构包含：报告背景、相似性检索结果、表格内容分析、科学结论四个部分；
    2. 详细解释蛋白质相关术语，分析数据间的关联性；
    3. 对比相似表格的异同点（如有），推测待分析表格的应用场景。

    素材信息：
    - 报告生成时间：{datetime.now().strftime('%Y年%m月%d日 %H:%M:%S')}
    - 待分析图片路径：{UNKNOWN_IMAGE_PATH}
    - 相似性检索结果：{
    f'找到相似图片「{similar_data["name"]}」（哈希差异值：{similar_data["diff"]}，背景：{similar_data["desc"]}）'
    if similar_data["is_similar"] else '未找到相似图片'
    }
    - 待分析表格识别内容：{unknown_recog}
    - 相似表格识别内容（如有）：{similar_recog if similar_data["is_similar"] else '无'}
    """

    try:
        # 调用模型生成报告
        completion = CLIENT.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": report_prompt}]
                }
            ],
            max_tokens=2000  # 足够长度容纳详细报告
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"报告生成错误: {str(e)}"


def save_report_to_word(report_content):
    try:
        # 获取当前脚本所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))

        # 确保输出目录存在，如果不存在则创建
        output_dir = os.path.join(current_dir, "reports")
        os.makedirs(output_dir, exist_ok=True)  # exist_ok=True 避免目录已存在时报错

        # 生成带时间戳的文件名
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"protein_report_{timestamp}.docx"

        # 正确拼接完整路径
        report_path = os.path.join(output_dir, filename)

        # 创建Word文档并添加内容
        doc = Document()
        doc.add_heading('蛋白质序列检测表格分析报告', 0)

        # 按段落和标题组织内容
        for para in report_content.split("\n"):
            if para.strip():  # 跳过空行
                # 识别一级标题（数字加点开头）
                if para.strip().startswith(("1.", "2.", "3.", "4.")):
                    doc.add_heading(para.strip(), level=1)
                # 识别二级标题（字母或数字加点）
                elif para.strip().startswith(("1.1", "1.2", "a.", "b.")):
                    doc.add_heading(para.strip(), level=2)
                else:
                    doc.add_paragraph(para.strip())

        # 保存文档
        doc.save(report_path)
        print(f"🎉 报告已成功保存至: {report_path}")
        return report_path  # 返回保存路径，方便后续使用

    except ImportError as e:
        print(f"导入错误: 请确保已安装python-docx库 (pip install python-docx)，错误信息: {str(e)}")
    except Exception as e:
        print(f"保存报告时发生错误: {str(e)}")
        return None


# --------------------------
# 【主流程：一键执行】
# --------------------------
if __name__ == "__main__":
    print("=" * 50)
    print("📋 蛋白质序列表格分析流程启动")
    print("=" * 50)

    # 1. 首次运行构建知识库
    if FIRST_BUILD_DB:
        print("\n1️⃣  正在构建知识库...")
        build_knowledge_base()
    else:
        print("\n1️⃣  跳过知识库构建（FIRST_BUILD_DB=False）")

    # 2. 相似性检索
    print("\n2️⃣  正在检索相似图片...")
    similar_data = search_similar_image()
    if not similar_data:
        print("⚠️  警告：知识库中未找到任何图片，请确认已正确构建知识库")
        exit()

    # 3. 调用通义千问VL识别图片
    print("\n3️⃣  正在识别待分析图片...")
    unknown_recog = qwen_vl_recognize(image_path=UNKNOWN_IMAGE_PATH)

    # 4. 识别相似图片（如有）
    similar_recog = None
    if similar_data["is_similar"]:
        print("\n4️⃣  正在识别相似图片...")
        similar_recog = qwen_vl_recognize(
            base64_str=similar_data["base64"],
            is_similar_img=True
        )

    # 5. 生成完整报告
    print("\n5️⃣  正在生成分析报告...")
    report_content = qwen_vl_generate_report(similar_data, unknown_recog, similar_recog)

    # 6. 保存报告
    save_report_to_word(report_content)

    print("\n" + "=" * 50)
    print("✅ 全流程执行完成！")
    print("=" * 50)
