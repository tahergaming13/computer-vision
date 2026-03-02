class GestureCalculator:
    """Converts gesture names into a calculator expression with one operation."""

    GESTURE_TO_SYMBOL = {
        '0': '0',
        '1': '1',
        '2': '2',
        '3': '3',
        '4': '4',
        '5': '5',
        'sum': '+',
        'minus': '-',
        'multiplication': '*',
        'division': '/',
        'equal': '='
    }

    OPERATORS = {"+", "-", "*", "/"}

    def __init__(self):
        self.expression = ""
        self.result = None
        self.operator_used = False
        self.locked = False

    def add_gesture(self, gesture_name):
        if gesture_name not in self.GESTURE_TO_SYMBOL:
            return self.expression, self.result

        symbol = self.GESTURE_TO_SYMBOL[gesture_name]

        if self.locked:
            return self.expression, self.result

        if symbol == "=":
            return self._try_evaluate()

        if symbol in self.OPERATORS:
            if not self.expression:
                return self.expression, self.result
            if self.operator_used:
                return self.expression, self.result

            self.expression += symbol
            self.operator_used = True
            return self.expression, self.result

        self.expression += symbol

        if self.operator_used:
            return self._try_evaluate(auto=True)

        return self.expression, self.result

    def _try_evaluate(self, auto=False):
        try:
            if not any(op in self.expression for op in self.OPERATORS):
                return self.expression, self.result

            if self.expression[-1] in self.OPERATORS:
                return self.expression, self.result

            self.result = eval(self.expression)
            self.locked = True
            return self.expression, self.result
        except ZeroDivisionError:
            self.result = "Div by Zero"
            self.locked = True
            return self.expression, self.result
        except Exception:
            if not auto:
                self.result = "Error"
                self.locked = True
            return self.expression, self.result

    def clear(self):
        self.expression = ""
        self.result = None
        self.operator_used = False
        self.locked = False
