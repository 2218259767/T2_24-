import math
from typing import List, Optional, Any, Callable, Set, Tuple
from dataclasses import dataclass, field
from collections import deque


# ==========================================
# 1. 数据结构定义
# ==========================================

@dataclass
class NumberItem:
	"""表示一个数字及其来源表达式"""
	value: float
	expression: str

	def __repr__(self):
		return f"{self.expression}={self.value:.2f}"


@dataclass
class ThoughtNode:
	"""思维树节点"""
	state: List[NumberItem]  # 当前剩余的数字列表
	parent: Optional['ThoughtNode'] = None
	operation: str = "init"  # 产生该节点的运算描述
	score: float = 0.0  # 评估分数
	depth: int = 0


# ==========================================
# 2. Tree of Thoughts 通用框架
# ==========================================

class TreeOfThoughts:
	"""Tree of Thoughts 实现"""

	def __init__(
			self,
			thought_generator: Callable[[List[NumberItem]], List[List[NumberItem]]],
			state_evaluator: Callable[[List[NumberItem]], float],
			goal_checker: Callable[[List[NumberItem]], bool],
			search_method: str = 'bfs'  # 'bfs' or 'dfs'
	):
		self.thought_generator = thought_generator
		self.state_evaluator = state_evaluator
		self.goal_checker = goal_checker
		self.search_method = search_method
		self.visited_states: Set[str] = set()

	def _get_state_key(self, state: List[NumberItem]) -> str:
		"""生成状态的唯一键，用于去重（排序后的数值元组）"""
		# 对数值进行排序，避免 [3, 8] 和 [8, 3] 被视为不同状态
		values = sorted([round(item.value, 5) for item in state])
		return str(values)

	def search(self, initial_state: List[NumberItem]) -> Optional[ThoughtNode]:
		"""执行搜索"""
		root = ThoughtNode(state=initial_state, score=0.5, depth=0)
		self.visited_states.clear()
		self.visited_states.add(self._get_state_key(initial_state))

		# 根据策略选择容器
		if self.search_method == 'bfs':
			container = deque([root])
		elif self.search_method == 'dfs':
			container = [root]
		else:
			raise ValueError("Unsupported search method. Use 'bfs' or 'dfs'.")

		while container:
			# BFS: popleft(), DFS: pop()
			current_node = container.popleft() if self.search_method == 'bfs' else container.pop()

			# 1. 检查是否达成目标
			if self.goal_checker(current_node.state):
				current_node.score = 1.0
				return current_node

			# 2. 剪枝：如果评估分数为0（死路），则不扩展
			# 注意：在24点中，除非只剩1个数且不对，否则通常分数为0.5继续搜索
			current_score = self.state_evaluator(current_node.state)
			if current_score == 0.0:
				continue

			# 3. 生成新思维（下一层状态）
			next_states_list = self.thought_generator(current_node.state)

			for next_state in next_states_list:
				state_key = self._get_state_key(next_state)

				# 状态去重
				if state_key in self.visited_states:
					continue

				self.visited_states.add(state_key)

				# 创建子节点
				child_node = ThoughtNode(
					state=next_state,
					parent=current_node,
					operation="op",
					depth=current_node.depth + 1
				)

				container.append(child_node)

		return None


# ==========================================
# 3. 24点求解器具体实现
# ==========================================

class Point24Solver:
	"""24点求解器"""

	def __init__(self, strategy: str = 'bfs'):
		self.tot = TreeOfThoughts(
			thought_generator=self.generate_thoughts,
			state_evaluator=self.evaluate_state,
			goal_checker=self.check_goal,
			search_method=strategy
		)

	def generate_thoughts(self, current_items: List[NumberItem]) -> List[List[NumberItem]]:
		"""
        生成器：从当前列表中任选2个数进行加减乘除，返回所有可能的新列表
        """
		if len(current_items) < 2:
			return []

		next_states = []
		n = len(current_items)

		# 双重循环遍历任取两个数
		for i in range(n):
			for j in range(n):
				if i == j:
					continue

				item1 = current_items[i]
				item2 = current_items[j]

				# 剩余未参与运算的数字
				remaining = [current_items[k] for k in range(n) if k != i and k != j]

				# 尝试四则运算
				# 1. 加法 (a+b)
				# 为避免重复，约定 i < j 时才做加法（因为加法满足交换律）
				if i < j:
					new_val = item1.value + item2.value
					new_expr = f"({item1.expression} + {item2.expression})"
					next_states.append(remaining + [NumberItem(new_val, new_expr)])

				# 2. 乘法 (a*b) - 同样利用交换律去重
				if i < j:
					new_val = item1.value * item2.value
					new_expr = f"({item1.expression} * {item2.expression})"
					next_states.append(remaining + [NumberItem(new_val, new_expr)])

				# 3. 减法 (a-b) - 不满足交换律，都要做
				new_val = item1.value - item2.value
				new_expr = f"({item1.expression} - {item2.expression})"
				next_states.append(remaining + [NumberItem(new_val, new_expr)])

				# 4. 除法 (a/b) - 注意除0错误
				if abs(item2.value) > 1e-6:
					new_val = item1.value / item2.value
					new_expr = f"({item1.expression} / {item2.expression})"
					next_states.append(remaining + [NumberItem(new_val, new_expr)])

		return next_states

	def evaluate_state(self, state: List[NumberItem]) -> float:
		"""
        评估函数
        1.0: 找到解
        0.0: 死局（剩1个数且不对）
        0.5: 中间状态
        """
		if len(state) == 1:
			if math.isclose(state[0].value, 24.0, rel_tol=1e-5):
				return 1.0
			else:
				return 0.0
		return 0.5

	def check_goal(self, state: List[NumberItem]) -> bool:
		"""检查是否达成目标"""
		return len(state) == 1 and math.isclose(state[0].value, 24.0, rel_tol=1e-5)

	def solve(self, numbers: List[int]) -> Optional[str]:
		"""
        求解24点
        Args:
            numbers: 4个数字 [1-13]
        Returns:
            表达式字符串，无解返回None
        """
		# 初始化状态：将数字转换为 NumberItem 对象
		initial_state = [NumberItem(float(x), str(x)) for x in numbers]

		# 执行搜索
		result_node = self.tot.search(initial_state)

		if result_node:
			# 结果通常被包裹在最外层括号中，可以去掉首尾括号美化一下
			expr = result_node.state[0].expression
			if expr.startswith('(') and expr.endswith(')'):
				expr = expr[1:-1]
			return f"{expr} = 24"
		else:
			return None


# ==========================================
# 4. 测试代码
# ==========================================

if __name__ == "__main__":
	# 测试 BFS
	print("=== Testing with BFS Strategy ===")
	solver_bfs = Point24Solver(strategy='bfs')
	test_cases = [
		[3, 3, 8, 8],  # 经典难题: 8/(3-8/3)
		[1, 1, 1, 1],  # 无解
		[1, 2, 3, 4],  # 简单: 1*2*3*4
		[5, 5, 5, 1],  # 分数运算: 5*(5-1/5)
	]

	for nums in test_cases:
		result = solver_bfs.solve(nums)
		print(f"Input: {nums} -> Result: {result}")

	print("\n=== Testing with DFS Strategy ===")
	# 测试 DFS
	solver_dfs = Point24Solver(strategy='dfs')
	for nums in test_cases:
		result = solver_dfs.solve(nums)
		print(f"Input: {nums} -> Result: {result}")