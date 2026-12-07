import ast
import math
import operator

BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp, "round": round,
             "abs": abs, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil}
NAMES = {"pi": math.pi, "e": math.e}


def value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = value(node.left), value(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](value(node.operand))
    if isinstance(node, ast.Name) and node.id in NAMES:
        return NAMES[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
            and not node.keywords and len(node.args) <= 4):
        return FUNCTIONS[node.func.id](*[value(a) for a in node.args])
    raise ValueError("Only numbers, arithmetic and the listed functions are allowed")


def run(args):
    expression = args["expression"].replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        result = value(ast.parse(expression, mode="eval").body)
    except ZeroDivisionError:
        return {"error": "Division by zero"}
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return {"error": str(exc) or "Invalid expression"}
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return {"expression": args["expression"], "result": result}
