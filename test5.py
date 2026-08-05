import os
import subprocess
import json
import re
from openai import OpenAI
from pathlib import Path
import urllib.request
import yaml
from html.parser import HTMLParser
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
# 加载环境变量
from dotenv import load_dotenv
load_dotenv()

# ============ 1. 初始化DeepSeek客户端 ============
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"  # DeepSeek官方接口
)
RECENT_MESSAGES = 10
COMPACT_AFTER_MESSAGES = int(os.environ.get("AGENT_MEMORY_COMPACT_AFTER", "18"))

ROOT = Path(__file__).resolve().parent#reslove将路径解析为绝对路径，parents[1]
MEMORY_DIR = ROOT / "memory"
TEMPLATES_DIR = ROOT / "templates"
SKILLS_DIR=Path(__file__).parent/"skills"#用于查找skills目录
COMPACT_PROMPT_PATH = TEMPLATES_DIR / "compact_prompt.md"
class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills = {}
        self._load_all()

    def _load_all(self):
        if not self.skills_dir.exists():
            return
        for f in sorted(self.skills_dir.rglob("SKILL.md")):
            text = f.read_text(encoding="utf-8",errors="replace")#读取文件得到原始字符串
            meta, body = self._parse_frontmatter(text)#调用函数进行解析
            name = meta.get("name", f.parent.name)
            self.skills[name] = {"meta": meta, "body": body, "path": str(f)}#存入字典

    def _parse_frontmatter(self, text: str) -> tuple:
        match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)", text, re.DOTALL)#字符串进行正则匹配
        if not match:
            return {}, text
        try:
            meta = yaml.safe_load(match.group(1)) or {}#将字符串解析为python字典
        except yaml.YAMLError:
            meta = {}
        return meta, match.group(2).strip()#提取body部分

    def get_descriptions(self) -> str:
        if not self.skills:
            return "(no skills available)"
        lines = []
        for name, skill in self.skills.items():
            desc = skill["meta"].get("description", "No description")
            tags = skill["meta"].get("tags", "")
            line = f"  - {name}: {desc}"
            if tags:
                line += f" [{tags}]"
            lines.append(line)
        return "\n".join(lines)

    def get_content(self, name: str) -> str:
        skill = self.skills.get(name)
        if not skill:
            return f"Error: Unknown skill '{name}'. Available: {', '.join(self.skills.keys())}"
        return f'<skill name="{name}">\n{skill["body"]}\n</skill>'

SKILL_LOADER = SkillLoader(SKILLS_DIR)

class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._parts = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = False
        if tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4"):
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self._parts.append(data)

    def get_text(self):
        return re.sub(r"\n{3,}", "\n\n", "".join(self._parts)).strip()


def web_fetch(url: str, extract_mode: str = "text", max_chars: int = 8000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(req, timeout=10,context=ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        return f"Error fetching {url}: {e}"

    if extract_mode == "text":
        parser = _TextExtractor()
        parser.feed(raw)
        text = parser.get_text()
    else:
        text = raw

    return text[:max_chars]

class MemoryStore:
    def __init__(self, memory_dir: Path, templates_dir: Path):
        self.memory_dir = memory_dir
        self.memory_file = memory_dir / "MEMORY.md"#长期记忆
        self.history_file = memory_dir / "history.jsonl"#原始聊天记录
        self.user_file = templates_dir / "USER.md"#用户画像

    def ensure_files(self):
        self.memory_dir.mkdir(parents=True, exist_ok=True)#不存在则创建memory/
        self.user_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.memory_file.exists():
            self.memory_file.write_text("# Long-term Memory\n\n", encoding="utf-8")
        if not self.user_file.exists():
            self.user_file.write_text("# User Profile\n\n", encoding="utf-8")
        if not self.history_file.exists():
            self.history_file.touch()#创建空文件

    def append_history(self, message: dict):
        self.ensure_files()
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),#当前时间
            "role": message.get("role"),
            "content": _json_safe(message.get("content")),#将python格式转化为json可写形式
        }
        with self.history_file.open("a", encoding="utf-8") as f:#a表示追加而不是覆写
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_memory(self) -> str:#读取memory.md并且返回字符串
        self.ensure_files()
        return self.memory_file.read_text(encoding="utf-8")

    def write_memory(self, text: str):#写入memory并把原来的全部替换
        self.ensure_files()
        self.memory_file.write_text(text.strip() + "\n", encoding="utf-8")

    def read_user(self) -> str:
        self.ensure_files()
        return self.user_file.read_text(encoding="utf-8")

    def write_user(self, text: str):
        self.ensure_files()
        self.user_file.write_text(text.strip() + "\n", encoding="utf-8")

    def today_episode_file(self) -> Path:#对应今天的文件，无创建，只是返回path
        return self.memory_dir / f"{datetime.now():%Y-%m-%d}.md"

    def read_today_episode(self) -> str:#今日episode按需存在
        self.ensure_files()
        path = self.today_episode_file()
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def append_episode(self, text: str):
        self.ensure_files()
        with self.today_episode_file().open("a", encoding="utf-8") as f:
            f.write("\n" + text.strip() + "\n")


MEMORY = MemoryStore(MEMORY_DIR, TEMPLATES_DIR)


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    return str(value)


def _messages_to_text(messages: list[dict]) -> str:
    lines = []
    for msg in messages:
        role = msg.get("role", "?")
        content = json.dumps(_json_safe(msg.get("content")), ensure_ascii=False)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


# ============== TodoList 计划与执行 ==============
# 维护一份内存中的 todo 列表，模型通过 update_todos 工具读写
# 每项形如 {"id": 1, "content": "...", "status": "pending|in_progress|completed"}
TODOS: list[dict] = []
VALID_STATUS = {"pending", "in_progress", "completed"}
STATUS_ICON = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}

def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "(当前无待办事项)"
    lines = []
    for t in todos:
        icon = STATUS_ICON.get(t.get("status", "pending"), "[?]")#字典.get(键，默认值),若键存在则返回对应值，不存在则返回指定的默认值，嵌套get
        lines.append(f"  {icon} {t.get('id')}. {t.get('content', '')}")
    return "\n".join(lines)

def update_todos(todos: list[dict]) -> str:
    global TODOS#声明使用全局变量
    cleaned = []#用于存放待办事项
    for i, t in enumerate(todos, start=1):#从1开始编号
        content = (t.get("content") or "").strip()#strip去掉空格
        if not content:
            continue
        status = t.get("status", "pending")
        if status not in VALID_STATUS:
            status = "pending"
        cleaned.append({"id": t.get("id", i), "content": content, "status": status})

    in_progress = [t for t in cleaned if t["status"] == "in_progress"]
    if len(in_progress) > 1:
        return "Error: 同一时间只能有一个 in_progress 任务，请重新规划。"

    TODOS = cleaned
    print("\n[计划已更新]")
    print(render_todos(TODOS))
    print()

    pending = [t for t in TODOS if t["status"] == "pending"]
    done = [t for t in TODOS if t["status"] == "completed"]
    summary = f"todos updated: total={len(TODOS)}, completed={len(done)}, in_progress={len(in_progress)}, pending={len(pending)}"
    return summary + "\n\n当前列表:\n" + render_todos(TODOS)


# ============== 公共工具分发：主循环与子代理共用 ==============
def execute_basic_tool(tool_name, args):

    if tool_name == "run_command":
        return run_command(args["command"])
    elif tool_name == "web_fetch":
        return web_fetch(
            args["url"],
            args.get("extract_mode", "text"),
            args.get("max_chars", 8000),
        )
    elif tool_name == "read_file":
        path = Path(args["path"])
        if not path.exists():
            return f"Error: 文件不存在：{path}"
        if not path.is_file():
            return f"Error: 该路径不是文件：{path}"
        return Path(args["path"]).read_text(
            encoding="utf-8"
        )
    elif tool_name == "write_file":
        path = Path(args["path"])
        content = args["content"]
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        if path.suffix.lower() in {".html", ".htm"}:#判断是不是html，只有html才会检查编码
            if not re.search(
                r"<meta\s+[^>]*charset\s*=",
                content,
                re.IGNORECASE,#忽略大小写
            ):
                head_match = re.search(
                    r"<head[^>]*>",
                    content,
                    re.IGNORECASE,
                )
                if head_match:#将charset放到head后处理
                    insert_position = head_match.end()
                    content = (
                        content[:insert_position]
                        + '\n<meta charset="UTF-8">'
                        + content[insert_position:]
                    )
                else:
                    content = (
                        '<meta charset="UTF-8">\n'
                        + content
                    )
        path.write_text(
            content,
            encoding="utf-8",
        )
        return f"OK: 已使用 UTF-8 写入 {path}"
    elif tool_name == "glob":
        return "\n".join(
            str(x)
            for x in Path(".").glob(args["pattern"])
        )
    elif tool_name == "grep":
        pattern = args["pattern"]
        search_path = Path(args.get("path", "."))
        matches = []
        try:
            regex = re.compile(pattern)#将字符串转化为正则对象
        except re.error as exc:
            return f"Error: 正则表达式错误：{exc}"

        if not search_path.exists():
            return f"Error: 搜索路径不存在：{search_path}"

        if search_path.is_file():
            files = [search_path]
        else:
            files = [
                path
                for path in search_path.rglob("*")#递归所有子目录
                if path.is_file()
            ]
        for file_path in files:#跳过常见的二进制文件，解码无意义
            if file_path.suffix.lower() in {
                ".exe",
                ".dll",
                ".pyc",
                ".pyd",
                ".zip",
                ".rar",
                ".7z",
                ".png",
                ".jpg",
                ".jpeg",
                ".gif",
                ".webp",
                ".pdf",
                ".doc",
                ".docx",
                ".xls",
                ".xlsx",
            }:
                continue
            try:
                text = file_path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )
            except (OSError, PermissionError):
                continue

            for line_number, line in enumerate(
                text.splitlines(),
                start=1,
            ):
                if regex.search(line):
                    matches.append(
                        f"{file_path}:{line_number}:{line}"
                    )
                    if len(matches) >= 500:
                        matches.append(
                            "结果达到500条，已停止搜索。"
                        )
                        return "\n".join(matches)
        if not matches:
            return "未找到匹配内容。"

        return "\n".join(matches)
    elif tool_name == "load_skill":
        return SKILL_LOADER.get_content(
            args["skill_name"]
        )
    return f"Unknown tool: {tool_name}"

# DeepSeek 函数调用格式的工具定义
SUBAGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "在终端执行一条 shell 命令并返回输出",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "要执行的 shell 命令"
                    }
                },
                "required": ["command"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "获取指定 URL 的网页内容，支持文本提取模式",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要访问的完整 URL"
                    },
                    "extract_mode": {
                        "type": "string",
                        "description": "提取模式：text（纯文本，默认）或 raw（原始 HTML）",
                        "enum": ["text", "raw"]
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "最大返回字符数，默认 8000",
                        "default": 8000
                    }
                },
                "required": ["url"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "加载指定技能的详细知识内容，在回答相关问题前调用",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {
                        "type": "string",
                        "description": "技能名称，必须是系统提示中列出的可用技能之一"
                    }
                },
                "required": ["skill_name"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径"
                    }
                },
                "required": ["path"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "写入文件内容（覆盖模式）",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径"
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的文件内容"
                    }
                },
                "required": ["path", "content"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "按 glob 模式搜索工作区文件（支持通配符如 *.py, **/*.txt）",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob 搜索模式，如 '**/*.py' 或 'src/**/*.md'"
                    }
                },
                "required": ["pattern"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "在工作区文件中搜索文本内容（支持正则表达式）",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "要搜索的正则表达式模式"
                    },
                    "path": {
                        "type": "string",
                        "description": "搜索起始路径，默认为当前目录",
                        "default": "."
                    }
                },
                "required": ["pattern"],
                "additionalProperties": False
            }
        }
    }
]
# ============== 子代理预设身份 ==============
# 身份在 system_prompt 中定义，工具白名单在代码中控制（不放进 prompt）。
def build_subagent_prompt(spec: dict, purpose="") -> str:
    fn = spec["function"]

    title = fn["name"]
    duty = fn["description"]

    tools = (
        fn["parameters"]
        .get("properties", {})
        .get("tools", {})
        .get("enum", [])
    )

    boundary = (
        "只能使用以下工具："
        + ", ".join(tools)
        if tools else
        "只能使用系统允许的工具"
    )

    purpose_text = (
        f"\n当前目的:{purpose}\n"
        if purpose
        else ""
    )

    return (
        f"你是{title}。\n"
        f"职责：{duty}\n"
        f"边界：{boundary}\n"
        f"{purpose_text}\n"
        "要求：\n"
        "1.只完成当前任务。\n"
        "2.必要时调用工具。\n"
        "3.不要派遣其它子代理。\n"
        "4.最后仅返回结果总结，不要输出思考过程。"
    )
def get_agent_tools(spec):

    names = (
        spec["function"]
        ["parameters"]
        ["properties"]
        ["tools"]
        ["enum"]
    )

    return [
        t for t in SUBAGENT_TOOLS
        if t["function"]["name"] in names
    ]
SUBAGENT_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "xinxisucha",
            "description": "通传小黄门 - 传话跑腿、快速探路、确认简单事实。只办轻量只读差事；若发现需要大改或长时间探索，回禀主控。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "需要执行的任务描述"
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["run_command", "read_file", "glob", "grep"],
                        "description": "可用工具列表"
                    },
                    "max_turns": {
                        "type": "integer",
                        "default": 8,
                        "description": "最大对话轮数"
                    }
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "wendangfenxi",
            "description": "查阅资料、阅读代码、整理提纲、归纳结论。只读不写；不得修改文件，只把文章总纲和关键判断回禀主控。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "需要查阅的文书或代码范围"
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["load_skill", "read_file", "glob", "grep"],
                        "description": "可用工具列表"
                    },
                    "max_turns": {
                        "type": "integer",
                        "default": 12,
                        "description": "最大对话轮数"
                    }
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "wangluopachong",
            "description": "外出查访、抓取网页、搜罗线索、比对资料来源。只读不写；运行命令时只许做查询类操作，不得改动本地文件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "需要调查的目标或范围"
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["run_command", "web_fetch", "load_skill", "read_file", "glob", "grep"],
                        "description": "可用工具列表"
                    },
                    "max_turns": {
                        "type": "integer",
                        "default": 15,
                        "description": "最大对话轮数"
                    }
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "zhiliangjiancha",
            "description": "清点文件、核对清单、校验结果、整理表册。只读不写；重点回禀差异、遗漏、风险点和可复核证据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "需要清点或核对的目录范围"
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["run_command", "read_file", "glob", "grep"],
                        "description": "可用工具列表"
                    },
                    "max_turns": {
                        "type": "integer",
                        "default": 12,
                        "description": "最大对话轮数"
                    }
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "kaifagongcheng",
            "description": " 修造工程、改写文件、搭建目录、跑命令验收。可读写可执行；动手前先看清现状，回禀时列出改了什么和验证结果。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "需要改造或实现的任务"
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["run_command", "web_fetch", "load_skill", "read_file", "write_file", "glob", "grep"],
                        "description": "可用工具列表"
                    },
                    "max_turns": {
                        "type": "integer",
                        "default": 20,
                        "description": "最大对话轮数"
                    }
                },
                "required": ["task"]
            }
        }
    }
]
'''"
xinxisucha
wendangfenxi
wangluopachong
zhiliangjiancha
kaifagongcheng
列表用于存放字典，各个字典的键是字符串
'''
SUBAGENT_TYPE_OPTIONS = [tool["function"]["name"] for tool in SUBAGENT_SPECS]

SUBAGENT_TYPE_SET = {tool["function"]["name"] for tool in SUBAGENT_SPECS}

def resolve_subagent_type(agent_type: str) -> str:
    normalized = (agent_type or "kaifagongcheng").strip()
    return normalized if normalized in SUBAGENT_TYPE_SET else "kaifagongcheng"

_SUBAGENT_COUNTER = 0

def run_subagent(
    task,
    agent_type="kaifagongcheng",
    purpose="",
    max_turns=None,
):
    global _SUBAGENT_COUNTER
    agent_type = resolve_subagent_type(agent_type)

    spec = next(
        (
            s
            for s in SUBAGENT_SPECS
            if s["function"]["name"] == agent_type
        ),
        None,
    )

    if spec is None:
        return f"Error: Unknown subagent '{agent_type}'"

    _SUBAGENT_COUNTER += 1
    label = f"子代理{_SUBAGENT_COUNTER}"

    print(f"\n[{label}开始]")
    print(f"类型: {agent_type}")
    print(f"目的: {purpose}")
    print(f"任务: {task}\n")

    system_prompt = build_subagent_prompt(spec, purpose)
    turns = (
    max_turns
    if max_turns is not None
    else
    spec["function"]["parameters"]["properties"]
    ["max_turns"].get("default",10)
)
    messages = [
        {
            "role": "user",
            "content": task,
        }
    ]
    for turn in range(turns):

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                *messages,
            ],
            tools=get_agent_tools(spec),
            tool_choice="auto",
        )

        msg = response.choices[0].message

        # 保存 assistant 回复
        messages.append(msg.model_dump())

        # 没有工具调用，说明完成
        if not msg.tool_calls:
            final = msg.content or ""
            print(
                f"[{label}完成] 共 {turn + 1} 轮，返回 {len(final)} 字\n"
            )
            return final
        # 执行 Tool
        for tc in msg.tool_calls:

            try:
                args = json.loads(tc.function.arguments)
            except Exception:
                args = {}

            result = execute_basic_tool(
                tc.function.name,
                args,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    print(f"[{label}] 达到最大轮数 {turns}")

    return "（子代理未能在限定回合内完成任务）"

# ============ 2. 系统提示词 ============
memory = MEMORY.read_memory()
user_profile = MEMORY.read_user()
today_episode = MEMORY.read_today_episode()
SYSTEM_PROMPT = f"""你是一个 helpful 的 AI 助手，用中文回答。可用技能：
{SKILL_LOADER.get_descriptions()}
**重要规则**:1.当用户的问题匹配某个技能时,必须先调用load_skill加载该技能
            2.根据技能指南中的步骤执行操作,严格按照指南中的API示例执行
            3.不匹配:用自己的知识回答
            4.当事情需要分成多个步骤才能完成的时候,先调用update_todos工具,把事情拆成完整的todolist(每条一句话,按顺序执行)
              拆分完成后按列表顺序一步一步执行:
              开始某一步前,把那一部的status改为in_progress(同一时间只能由一项in_progress)
              该步办完后立刻改为completed,并执行下一步
            5.简单的问题不需要生成todolist,直接回答即可
            5. 遇到细节繁多但与主线对话无关的差事（如抓多个网页、批量跑命令、查找文件内容、
               探索性搜索），应**派遣子代理**(dispatch_subagent)去办，主上下文只听汇报即可。
            6. 若多件差事互不依赖，可在同一次回复中同时派遣多个子代理，并发执行节省时间。
            7.若差事互相依赖，你必须使用串行执行防止结果出现问题。
【长期记忆 MEMORY.md】
{memory}

【用户画像 USER.md】
{user_profile}

【今日情景记忆】
{today_episode or "(今天还没有压缩出的情景记忆)"}
【子代理身份选择】
优先选择权限最窄、职责最贴合的子代理：
- xinxisucha(信息速查)：轻量只读，适合短命令、快速确认、跑腿探路。
- wendangfenxi(文档分析)：只读文书，适合阅读代码、整理提纲、归纳结论。
- wangluopachong(网络爬虫)：只读查访，适合抓网页、查资料、探索性搜索。
- zhiliangjiancha(质量检查)：只读核验，适合盘点文件、校对清单、检查遗漏。
- kaifagongcheng(开发工程)：可读写可执行，适合修改文件、搭建工程、落地实现。

"""

# ============ 3. 工具定义（DeepSeek格式） ============
TOOLS =[
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "在终端执行一条 shell 命令并返回输出",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "要执行的 shell 命令"
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "获取指定 URL 的网页内容，支持文本提取模式",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要访问的完整 URL"
                    },
                    "extract_mode": {
                        "type": "string",
                        "description": "提取模式：text（纯文本，默认）或 raw（原始 HTML）"
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "最大返回字符数，默认 8000"
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "加载指定技能的详细知识内容，在回答相关问题前调用",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {
                        "type": "string",
                        "description": "{技能名称，必须是系统提示中列出的可用技能之一"
                    }
                },
                "required": ["skill_name"]
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name": "update_todos",
            "description": (
                    "创建或更新当前差事的 todolist。"
                    "传入完整的 todos 数组（每次都是全量覆盖，而非增量）。"
                    "用于:拆解多步骤任务、推进任务状态(pending → in_progress → completed)。"
                    "约束：同一时间至多一个任务为 in_progress。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "todos": {
                            "type": "array",
                            "description": "完整的 todo 列表，按执行顺序排列",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id":      {"type": "integer", "description": "序号，从 1 开始"},
                                    "content": {"type": "string",  "description": "这一步要做什么"},
                                    "status":  {
                                        "type": "string",
                                        "enum": ["pending", "in_progress", "completed"],
                                        "description": "状态"
                                    }
                                },
                                "required": ["id", "content", "status"]
                            }
                        }
                    },
                    "required": ["todos"]
                }
                }
        
    },
    {
        "type":"function",
        "function":{
            "name": "dispatch_subagent",
            "description":(
                "派遣一个独立子代理执行耗时任务。适用于网页搜索、批量读取文件、代码分析、大量grep搜索、目录扫描等,不要用于简单回答。"
            ),
            "parameters":{
                "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "交代给子代理的事情说明"
                },
                "agent_type": {
                    "type": "string",
                    "enum": SUBAGENT_TYPE_OPTIONS,
                    "description": (
                        "xinxisucha(信息速查)。wendangfenxi(文档分析)。wangluopachong(网络爬虫)。zhiliangjiancha(质量检查)。kaifagongcheng(开发工程)"
                    )
                },
                "purpose": {
                    "type": "string",
                    "description": "一句话用途标签（可选），仅用于终端打印"
                }
            },
            "required": ["task", "agent_type"]

            }
        }
    }
]
# ============ 4. 工具执行函数 ============
def run_command(command: str) -> str:
    result = subprocess.run(command, shell=True, capture_output=True, text=True,encoding="utf-8",errors="replace")
    return result.stdout or result.stderr

# ============ 5. 对话主循环 ============
history = [
    {"role": "system", "content": SYSTEM_PROMPT}  # ← DeepSeek把system放这里
]


def compact_history(history: list[dict]) -> list[dict]:
    if len(history) <= COMPACT_AFTER_MESSAGES:
        return history
    # 始终保留 system 消息
    system_messages = [
        message
        for message in history
        if message.get("role") == "system"
    ]
    non_system_messages = [
        message
        for message in history
        if message.get("role") != "system"
    ]
    if len(non_system_messages) <= RECENT_MESSAGES:
        return history
    split_index = len(non_system_messages) - RECENT_MESSAGES
    # 防止从 tool 消息中间开始保留
    while (
        split_index > 0
        and non_system_messages[split_index].get("role") == "tool"
    ):
        split_index -= 1

    old_messages = non_system_messages[:split_index]
    recent_messages = non_system_messages[split_index:]
    if not old_messages:
        return history
    try:
        prompt_template = COMPACT_PROMPT_PATH.read_text(
            encoding="utf-8"
        )

        prompt = prompt_template.format(
            old_conversation=_messages_to_text(old_messages),
            current_memory=MEMORY.read_memory(),
            current_user=MEMORY.read_user(),
            today_episode=MEMORY.read_today_episode(),
            now_hhmm=datetime.now().strftime("%H:%M"),
        )
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是严格的记忆压缩器。"
                "只能输出三个完整 XML 标签："
                "<episode>、<updated_memory>、<updated_user>。"
                "禁止输出 Markdown、代码块、解释或其他文字。"
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_tokens=3000,
            temperature=0,
        )
        text = (
            response.choices[0].message.content
            or ""
        )
    except Exception as exc:
        print(f"[记忆压缩失败，保留完整 history]: {exc}")
        return history

    episode = _extract_tag(text, "episode")
    updated_memory = _extract_tag(text, "updated_memory")
    updated_user = _extract_tag(text, "updated_user")
    if episode:
        MEMORY.append_episode(episode)
    if updated_memory:
        MEMORY.write_memory(updated_memory)
    if updated_user:
        MEMORY.write_user(updated_user)
    print(
        f"[记忆已压缩]: "
        f"old={len(old_messages)} "
        f"recent={len(recent_messages)}"
    )
    return system_messages + recent_messages
while True:
    user_input = input("你：")
    if user_input.lower() in ["exit", "quit", "退出"]:
        print("已退出")
        break    
    # 添加用户消息
    history.append({"role": "user", "content": user_input})    
    while True:
        # 调用DeepSeek API
        MAX_tokens=10000
        response = client.chat.completions.create(
            model="deepseek-chat",  # 或 deepseek-reasoner
            messages=history,
            tools=TOOLS,
            tool_choice="auto",  # 让模型自动决定是否用工具
            max_tokens=MAX_tokens,
            temperature=0.7,
        )
        message = response.choices[0].message
        # 保存 assistant 回复
        history.append(message.model_dump())
        # ============================
        # 没有 Tool Call
        # ============================
        if not message.tool_calls:
            print(f"[Agent回答]: {message.content}\n")
            if TODOS:
                unfinished = [
                    t for t in TODOS
                    if t["status"] != "completed"
                ]
                if unfinished:

                    print("[计划尚未办妥，继续执行...]")
                    print(render_todos(TODOS))
                    print()
                    reminder_message = {
                        "role": "user",
                        "content":
                            "差事尚未办妥，以下任务仍未完成，请继续执行，并按规矩更新 Todo：\n"
                            + render_todos(TODOS)
                    }
                    history.append(reminder_message)
                    continue
            print("[最终计划状态 - 全部办妥]")
            print(render_todos(TODOS))
            print()
            TODOS = []
            history = compact_history(history)
            break
        # ============================
        # Tool Call
        # ============================
        tool_calls = message.tool_calls
        dispatch_calls = [
            tc
            for tc in tool_calls
            if tc.function.name == "dispatch_subagent"
        ]
        other_calls = [
            tc
            for tc in tool_calls
            if tc.function.name != "dispatch_subagent"
        ]
        results_map = {}
        # ----------------------------
        # 普通 Tool
        # ----------------------------
        for tool_call in other_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(
                tool_call.function.arguments
            )#转化为字典
            call_id = tool_call.id
            if tool_name in (
                "run_command",
                "web_fetch",
                "load_skill",
                "read_file",
                "write_file",
                "glob",
                "grep",
            ):
                results_map[call_id] = execute_basic_tool(
                    tool_name,
                    arguments,
                )
            elif tool_name == "update_todos":
                results_map[call_id] = update_todos(
                    arguments.get("todos", [])
                )
            else:
                results_map[call_id] = (
                    f"Error: Unknown tool '{tool_name}'"
                )
        # ----------------------------
        # SubAgent
        # ----------------------------
        if len(dispatch_calls) > 1:

            print(f"\n[并发派遣 {len(dispatch_calls)} 个子代理...]\n")
            def _run_one(tool_call):
                args = json.loads(
                    tool_call.function.arguments
                )
                return (
                    tool_call.id,
                    run_subagent(
                        task=args.get("task", ""),
                        agent_type=args.get(
                            "agent_type",
                            "kaifagongcheng",
                        ),
                        purpose=args.get(
                            "purpose",
                            "",
                        ),
                    ),
                )
            with ThreadPoolExecutor(
                max_workers=len(dispatch_calls)
            ) as pool:
                for call_id, summary in pool.map(
                    _run_one,
                    dispatch_calls,
                ):
                    print(
                        f"[主上下文压缩]: 子代理仅向主 history 追加 {len(summary)} 字\n"
                    )
                    results_map[call_id] = summary
        else:
            for tool_call in dispatch_calls:
                args = json.loads(
                    tool_call.function.arguments
                )
                summary = run_subagent(
                    task=args.get("task", ""),
                    agent_type=args.get(
                        "agent_type",
                        "kaifagongcheng",
                    ),
                    purpose=args.get(
                        "purpose",
                        "",
                    ),
                )
                print(
                    f"[主上下文压缩]: 子代理仅向主 history 追加 {len(summary)} 字\n"
                )
                results_map[tool_call.id] = summary
        # ============================
        # Tool Result（DeepSeek 官方格式）
        # ============================
        for tc in tool_calls:
            tool_message={
                "role": "tool",
                "tool_call_id": tc.id,
                "content": results_map[tc.id],
            }
            history.append(tool_message)
            MEMORY.append_history(tool_message)
        '''
        流程：
        AI判断是否需要调用工具
        需要调用：调用指定工具'''