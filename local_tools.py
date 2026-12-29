import ast
import math
import re
from decimal import Decimal, localcontext
from fractions import Fraction

MAX_FACTORIAL = 10_000
FACTORIAL_BITS = 120_000


# Arithmetic is evaluated locally using a bounded AST. The allowlist excludes
# names, function calls, attribute lookup and executable code.
def arithmetic_expression(question: str) -> str | None:
    expression = question.strip().casefold()
    expression = re.sub(r"^(?:what is|what's|how much is|calculate|compute|hesapla)\s+", "", expression)
    expression = re.sub(r"\s*(?:kaç(?:tır)?|(?:sonucu\s+)?nedir|ne eder|equals)\s*[?.!]*$", "", expression)
    expression = re.sub(r"\s+(?:hesapla|hesaplar mısın|kaç eder)\s*[?.!]*$", "", expression)
    expression = expression.rstrip(" ?=.")
    expression = re.sub(r"^(?:factorial of|faktöriyel)\s+([0-9]+)$", r"\1!", expression)
    expression = re.sub(r"^(?:factorial|faktöriyel)\(([0-9]+)\)$", r"\1!", expression)
    expression = re.sub(r"(?<=\d)\s*(?:faktöriyel(?:i|ini)?|factorial)\b", "!", expression)
    expression = expression.translate(str.maketrans("×÷−,", "*/-.")).replace("^", "**")
    # Preserve postfix factorial. Even invalid numeric requests stay on the
    # deterministic path so a model cannot invent a result on a parse error.
    if "!" in expression and re.fullmatch(r"[0-9+*/().!\s-]+", expression):
        return expression
    if not expression or len(expression) > 128:
        return None
    if not re.fullmatch(r"[0-9+*/().\s-]+", expression) or "//" in expression:
        return None
    if not re.search(r"[+*/-]", expression[1:]):
        return None
    if any(len(number.replace(".", "")) > 8 for number in re.findall(r"\d+(?:\.\d+)?", expression)):
        return None
    # Treat a number with leading zeroes as ordinary decimal notation.
    expression = re.sub(r"(?<![\d.])0+(?=\d)", "", expression)
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    return expression


def calculate_arithmetic(expression: str) -> str:
    """Return the exact result when possible, without calling the language model."""
    bit_limit = FACTORIAL_BITS if "!" in expression else 4096
    if "!" in expression:
        if (len(expression) > 128 or not re.fullmatch(r"[0-9+*/().!\s-]+", expression)
                or re.search(r"!\s*!|\d{9}", expression)):
            raise ValueError("Unsupported factorial expression")
        expression = re.sub(r"(?<![\d.])0+(?=\d)", "", expression)
        # An internal AST marker gives ! postfix precedence, including (a+b)!.
        # No attribute lookup, eval or generated code is executed.
        expression = expression.replace("!", " .factorial")
    try:
        root = ast.parse(expression, mode="eval").body
    except SyntaxError as error:
        raise ValueError("Invalid expression") from error

    def evaluate(node: ast.AST) -> Fraction:
        result = compute(node)
        if max(result.numerator.bit_length(), result.denominator.bit_length()) > bit_limit:
            raise ValueError("Result too large")
        return result

    def compute(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Attribute) and node.attr == "factorial":
            operand = evaluate(node.value)
            if operand.denominator != 1 or not 0 <= operand <= MAX_FACTORIAL:
                raise ValueError("Factorial argument out of range")
            return Fraction(math.factorial(operand.numerator))
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 32:
                bits = max(left.numerator.bit_length(), left.denominator.bit_length())
                if bits * abs(right.numerator) <= 4096:
                    return left ** right.numerator
        raise ValueError("Unsupported arithmetic operation")

    result = evaluate(root)
    if result.denominator == 1:
        # Exact integer conversion without changing Python's process-wide digit limit.
        return format(Decimal(result.numerator), "f")
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 4096:
        return format(Decimal(result.numerator), "f") + "/" + format(Decimal(result.denominator), "f")
    denominator = result.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    with localcontext() as context:
        context.prec = max(40, result.numerator.bit_length() + result.denominator.bit_length())
        decimal = Decimal(result.numerator) / Decimal(result.denominator)
        if denominator == 1:
            return format(decimal, "f")
        approximate = format(decimal, ".12g")
    return f"{result.numerator}/{result.denominator} ≈ {approximate}"


def drawing_request(question):
    text = question.strip().lower().replace("i̇", "i").strip(" .!?")
    plot = re.fullmatch(r"(?:/?grafik|/?plot)\s+(.+)|(.+?)\s+grafiğini çiz", text)
    if plot:
        return "plot", plot[1] or plot[2]
    if re.fullmatch(r"(?:y|f\(x\))\s*=\s*.+? çiz", text):
        return "plot", text[:-4]
    draw = re.fullmatch(r"(?:/?çiz|/?draw)\s+(.+)|(.+?)\s+çiz(?:er misin)?", text)
    if draw:
        subject = draw[1] or draw[2]
        if re.fullmatch(r"[x0-9+*/^.() -]+", subject) and "x" in subject:
            return "plot", subject
        return "draw", subject
    return None


def plot_svg(expression):
    source = re.sub(r"^(?:y|f\(x\))\s*=\s*", "", expression).replace("^", "**")
    if len(source) > 128:
        raise ValueError
    try:
        tree = ast.parse(source, mode="eval").body
    except SyntaxError as error:
        raise ValueError from error
    if len(list(ast.walk(tree))) > 64:
        raise ValueError
    functions = {"sin": math.sin, "cos": math.cos, "sqrt": math.sqrt,
                 "log": math.log, "abs": abs, "exp": math.exp}

    def value(n, x):
        if isinstance(n, ast.Name) and n.id in ("x", "pi"):
            return x if n.id == "x" else math.pi
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            return value(n.operand, x) * (-1 if isinstance(n.op, ast.USub) else 1)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in functions and len(n.args) == 1 and not n.keywords):
            return functions[n.func.id](value(n.args[0], x))
        if isinstance(n, ast.BinOp):
            a, b = value(n.left, x), value(n.right, x)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
            if isinstance(n.op, ast.Pow) and abs(b) <= 16:
                return math.pow(a, b)
        raise ValueError

    path = []
    previous = None
    for i in range(801):
        try:
            y = value(tree, (i - 400) / 40)
        except (ArithmeticError, ValueError):
            previous = None
            continue
        if not math.isfinite(y) or abs(y) > 12:
            previous = None
            continue
        command = "M" if previous is None or abs(previous - y) > 4 else "L"
        path.append(f"{command}{i},{240 - y * 20:.2f}")
        previous = y
    if not any(p.startswith("L") for p in path):
        raise ValueError
    grid = ''.join(f'<path d="M{i} 0v480" stroke="#ded8d3"/>' for i in range(0,801,40))
    grid += ''.join(f'<path d="M0 {i}h800" stroke="#ded8d3"/>' for i in range(0,481,40))
    labels = ''.join(f'<text x="{404+i*40}" y="258">{i}</text>' for i in range(-8,9,2))
    labels += ''.join(f'<text x="405" y="{236-i*20}">{i}</text>' for i in range(-10,11,2) if i)
    return canvas(grid + '<path d="M0 240h800M400 0v480" stroke="#242424"/>' + labels
                  + f'<path d="{" ".join(path)}" stroke="#bd0010" stroke-width="3" fill="none"/>')


def canvas(body):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="800" height="480" viewBox="0 0 800 480">'
            '<rect width="800" height="480" fill="#faf8f5"/>' + body + '</svg>')


SCENE_PROMPT = """Design a recognizable flat illustration of the requested subject.
Return only JSON {"shapes":[["circle","#ba0012",400,240,100]]}.
Canvas 800x480, origin top left. Use 1-20 layered shapes. Each array starts with
type and hex color #RRGGBB then integer coordinates. circle cx cy radius,
rect x y width height, line x1 y1 x2 y2, polygon x1 y1 x2 y2 x3 y3 ...
No code, no text."""


def scene_svg(shapes):
    if not isinstance(shapes, list) or not 1 <= len(shapes) <= 24:
        raise ValueError
    body = []
    for item in shapes:
        if not isinstance(item, list) or not 5 <= len(item) <= 34:
            raise ValueError
        kind, color, *points = item
        if not isinstance(color, str) or not re.fullmatch("#[0-9a-fA-F]{6}", color):
            raise ValueError
        if any(type(p) is not int or not 0 <= p <= 800 for p in points):
            raise ValueError
        if kind == "polygon" and len(points) >= 6 and len(points) % 2 == 0:
            attrs = 'points="' + " ".join(map(str, points)) + '"'
        else:
            keys = {"circle": "cx cy r", "rect": "x y width height", "line": "x1 y1 x2 y2"}
            if not isinstance(kind, str) or kind not in keys:
                raise ValueError
            attrs = " ".join(f'{k}="{v}"' for k, v in zip(keys[kind].split(), points, strict=True))
        body.append(f'<{kind} {attrs} fill="{color}" stroke="{color}" stroke-width="3"/>')
    return canvas("".join(body))


# Natural-language shortcuts. Inputs are data only, never Python source.
NUMBER = r"([+-]?[0-9]{1,12}(?:[.,][0-9]{1,10})?)"
UNITS = (
    {"mm": ".001", "cm": ".01", "m": "1", "km": "1000", "inç": ".0254", "ft": ".3048", "mil": "1609.344"},
    {"mg": ".001", "g": "1", "kg": "1000", "ton": "1000000"},
    {"ml": ".001", "cl": ".01", "l": "1", "litre": "1", "m³": "1000"},
    {"sn": "1", "saniye": "1", "dk": "60", "dakika": "60", "saat": "3600", "gün": "86400", "hafta": "604800"},
    {"m²": "1", "km²": "1000000", "hektar": "10000", "dönüm": "1000"},
)


def number(value):
    return Decimal(value.replace(",", "."))


def display(value):
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError
        return format(value, ".12g")
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def linear_side(source):
    """Collect coefficients of signed terms like 3x - 2 + x."""
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?(?:\*?x)?|x)(?:[+-](?:\d+(?:\.\d+)?(?:\*?x)?|x))*", source):
        raise ValueError
    a = b = Fraction(0)
    for term in re.findall(r"[+-]?[^+-]+", source):
        if term.endswith("x"):
            coeff = term[:-1].rstrip("*")
            a += Fraction(coeff + "1" if coeff in ("", "+", "-") else coeff)
        else:
            b += Fraction(term)
    return a, b


def everyday_tool(question):
    """Return a trace and answer, or None for ordinary chat."""
    if len(question) > 512:
        return None
    text = question.casefold().replace("i̇", "i").replace("’", "'").strip(" .?\n")
    text = text.replace("−", "-").replace("×", "*")
    text = re.sub(r"^(?:hesapla|çöz|calculate|solve)\s+", "", text)
    text = re.sub(r"\s+(?:hesapla|çöz|nedir|kaçtır|kaç|kaç eder)$", "", text)
    match = re.fullmatch(NUMBER + r"\s*'?(?:nin|nın|nun|nün|in|ın|un|ün)?\s*(?:%|yüzde)\s*" +
                         NUMBER + r"\s*'?(?:si|sı|su|sü|i|ı|u|ü)?", text)
    if match:
        return "Yüzde", display(number(match[1]) * number(match[2]) / 100)
    match = re.fullmatch(NUMBER + r"\s*%\s+(?:of\s+)?" + NUMBER, text)
    if match:
        return "Yüzde", display(number(match[1]) * number(match[2]) / 100)
    match = re.fullmatch(NUMBER + r"\s*([a-zçüöğşı²³°]+)\s+(?:kaç|to|in|→)\s+([a-zçüöğşı²³°]+)", text)
    if match:
        value = number(match[1])
        source, target = match[2], match[3]
        for units in UNITS:
            if source in units and target in units:
                result = value * Decimal(units[source]) / Decimal(units[target])
                return "Birim dönüşümü", f"{display(result)} {target}"
        scales = {"c", "f", "°c", "°f"}
        if source in scales and target in scales:
            if source[-1] != target[-1]:
                value = value * 9 / 5 + 32 if source[-1] == "c" else (value - 32) * 5 / 9
            return "Sıcaklık", f"{display(value)} °{target[-1].upper()}"
        if any(source in u or target in u for u in UNITS):
            raise ValueError("Bu iki birim arasında desteklenen bir dönüşüm yok.")
    match = re.fullmatch(r"(?:karekök\s*|√\s*|sqrt\s*)" + NUMBER, text)
    if match:
        value = number(match[1])
        if value < 0:
            raise ValueError("Negatif sayıların gerçek karekökü yoktur.")
        return "Karekök", display(value.sqrt())
    match = re.fullmatch(r"(sin|cos|tan|ln|log|log10|sqrt|abs)\s*\(\s*" + NUMBER + r"\s*(°|derece)?\s*\)", text)
    if match:
        op, raw, degree = match.groups()
        value = float(number(raw))
        if degree:
            if op not in {"sin", "cos", "tan"}:
                raise ValueError("Derece yalnızca trigonometrik işlemlerde kullanılabilir.")
            if op == "tan" and value % 180 == 90:
                raise ValueError("Bu açıda tanjant tanımsızdır.")
            value = math.radians(value)
        functions = {"sin": math.sin, "cos": math.cos, "tan": math.tan, "ln": math.log,
                     "log": math.log, "log10": math.log10, "sqrt": math.sqrt, "abs": abs}
        try:
            return "Bilimsel hesap", display(functions[op](value))
        except ValueError as exc:
            raise ValueError("Bu işlem gerçek sayılarda tanımsız.") from exc
    match = re.fullmatch(r"(ebob|ekok|gcd|lcm|kombinasyon|permütasyon)\s*[:(]?\s*(\d{1,9})[ ,;]+(\d{1,9})\)?", text)
    if match:
        op, a, b = match[1], int(match[2]), int(match[3])
        if op in ("kombinasyon", "permütasyon") and not (b <= a <= 500):
            raise ValueError("Kombinasyon ve permütasyon için 0 ≤ r ≤ n ≤ 500 olmalı.")
        fn = {"ebob": math.gcd, "gcd": math.gcd, "ekok": math.lcm, "lcm": math.lcm,
              "kombinasyon": math.comb, "permütasyon": math.perm}[op]
        return op.upper(), str(fn(a, b))
    match = re.fullmatch(r"(ortalama|medyan|toplam|istatistik|standart sapma|mean|median|sum)[: ]+([0-9.,; +\-]+)", text)
    if match:
        import statistics
        parts = re.split(r"[;\s]+" if ";" in match[2] else r"[,\s]+", match[2].strip())
        if not all(re.fullmatch(NUMBER, part) for part in parts):
            raise ValueError("Sayıları boşlukla, ondalıklı değerleri noktalı virgülle ayır.")
        values = list(map(number, parts))
        measures = {"Ortalama": statistics.mean(values), "Medyan": statistics.median(values),
                    "Toplam": sum(values), "Standart sapma": statistics.pstdev(values),
                    "En küçük": min(values), "En büyük": max(values)}
        key = {"mean": "Ortalama", "median": "Medyan", "sum": "Toplam"}.get(match[1], match[1].capitalize())
        if key in measures:
            return "İstatistik", display(measures[key])
        return "İstatistik", "\n\n".join(f"{k}: {display(v)}" for k, v in measures.items())
    match = re.fullmatch(r"(\d{2}\.\d{2}\.\d{4})\s+(?:ile\s+)?(\d{2}\.\d{2}\.\d{4})(?: arası(?:nda)? kaç gün)?", text)
    if match:
        from datetime import datetime
        try:
            first, last = (datetime.strptime(day, "%d.%m.%Y") for day in match.groups())
        except ValueError as exc:
            raise ValueError("Geçerli iki tarih gir. Örnek: 01.02.2026 01.03.2026") from exc
        return "Tarih farkı", f"{abs((last - first).days)} gün"
    if "x" in text and text.count("=") == 1 and re.fullmatch(r"[0-9x., +*=-]+", text):
        try:
            left, right = text.replace(" ", "").replace(",", ".").split("=")
            a, b = linear_side(left)
            c, d = linear_side(right)
        except ValueError as exc:
            raise ValueError("Birinci dereceden denklem gir. Örnek: 2x + 3 = 11") from exc
        if a == c:
            return "Denklem", "Sonsuz çözüm var." if b == d else "Çözüm yok."
        return "Denklem", f"x = {(d - b) / (a - c)}"
    return None
