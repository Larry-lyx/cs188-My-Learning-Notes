# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        food_score = 0
        if len(newFood.asList()) > 0:
            nearest_distance = 1e9
            for food in newFood.asList():
                nearest_distance = min(nearest_distance , manhattanDistance(newPos , food))
                food_score = 9 / nearest_distance
        
        ghost_score = 0
        nearest_distance = 1e9
        for ghost in newGhostStates:
            nearest_distance = min(nearest_distance , manhattanDistance(newPos , ghost.configuration.pos))
        if nearest_distance:
            ghost_score = -10 / nearest_distance
        return successorGameState.getScore() + food_score + ghost_score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    def getValue(self , gameState : GameState , agentIndex , depth):
        # 获取状态价值函数
        legalActions = gameState.getLegalActions(agentIndex)
        if len(legalActions) == 0:
            return self.evaluationFunction(gameState)
        
        if agentIndex == 0:
            # 更新当前探索深度
            depth += 1
            # 终止节点条件，返回估值函数
            if depth == self.depth:
                return self.evaluationFunction(gameState)
            else:
                return self.max_value(gameState , agentIndex , depth)
        elif agentIndex > 0:
            return self.min_value(gameState , agentIndex , depth)
    
    def max_value(self , gameState : GameState , agentIndex , depth):
        maxx = -1e9
        legalActions = gameState.getLegalActions(agentIndex)
        for action in legalActions:
            value = self.getValue(gameState.generateSuccessor(agentIndex , action) , (agentIndex + 1) % gameState.getNumAgents() , depth)
            if value is not None and value > maxx:
                maxx = value
        return maxx
    
    def min_value(self , gameState : GameState , agentIndex , depth):
        minn = 1e9
        legalActions = gameState.getLegalActions(agentIndex)
        for action in legalActions:
            value = self.getValue(gameState.generateSuccessor(agentIndex , action) , (agentIndex + 1) % gameState.getNumAgents() , depth)
            if value is not None and value < minn:
                minn = value
        return minn
    
    def getAction(self, gameState: GameState):
        # 根节点的行动选择
        maxx = - 1e9
        best_action = None
        for action in gameState.getLegalActions(agentIndex=0):
            value = self.getValue(gameState.generateSuccessor(agentIndex=0 , action=action) , agentIndex=1 , depth=0)
            if value is not None and value > maxx:
                maxx = value
                best_action = action
        return best_action

class AlphaBetaAgent(MultiAgentSearchAgent):
    def getValue(self , gameState : GameState , agentIndex , depth , alpha , beta):
        # 获取状态价值函数
        legalActions = gameState.getLegalActions(agentIndex)
        if len(legalActions) == 0:
            return self.evaluationFunction(gameState)
        
        if agentIndex == 0:
            # 更新当前探索深度
            depth += 1
            # 终止节点条件，返回估值函数
            if depth == self.depth:
                return self.evaluationFunction(gameState)
            else:
                return self.max_value(gameState , agentIndex , depth , alpha , beta)
        elif agentIndex > 0:
            return self.min_value(gameState , agentIndex , depth , alpha , beta)
    
    def max_value(self , gameState : GameState , agentIndex , depth , alpha , beta):
        # 当前是最大值节点，从父节点继承beta，只要子节点大于beta则无需继续搜索其他子节点
        maxx = -1e9
        legalActions = gameState.getLegalActions(agentIndex)
        for action in legalActions:
            value = self.getValue(gameState.generateSuccessor(agentIndex , action) , (agentIndex + 1) % gameState.getNumAgents() , depth , alpha , beta)
            if value is not None and value > maxx:
                maxx = value
            if maxx > beta:
                return maxx
            alpha = max(alpha , maxx) # 更新alpha
        return maxx
    
    def min_value(self , gameState : GameState , agentIndex , depth , alpha , beta):
        # 当前是最小值节点，从父节点继承alpha，只要子节点小于alpha则无需继续搜索其他子节点
        minn = 1e9
        legalActions = gameState.getLegalActions(agentIndex)
        for action in legalActions:
            value = self.getValue(gameState.generateSuccessor(agentIndex , action) , (agentIndex + 1) % gameState.getNumAgents() , depth , alpha , beta)
            if value is not None and value < minn:
                minn = value
            if minn < alpha:
                return minn
            beta = min(beta , minn) # 更新beta
        return minn
    
    def getAction(self, gameState: GameState):
        # 根节点的行动选择
        maxx = - 1e9
        alpha = -1e9
        best_action = None
        for action in gameState.getLegalActions(agentIndex=0):
            value = self.getValue(gameState.generateSuccessor(agentIndex=0 , action=action) , agentIndex=1 , depth=0 , alpha=alpha , beta=1e9)
            if value is not None and value > maxx:
                maxx = value
                best_action = action
            alpha = max(alpha , maxx) # 更新alpha
        return best_action

class ExpectimaxAgent(MultiAgentSearchAgent):
    def getValue(self , gameState : GameState , agentIndex , depth):
        # 获取状态价值函数
        legalActions = gameState.getLegalActions(agentIndex)
        if len(legalActions) == 0:
            return self.evaluationFunction(gameState)
        
        if agentIndex == 0:
            # 更新当前探索深度
            depth += 1
            # 终止节点条件，返回估值函数
            if depth == self.depth:
                return self.evaluationFunction(gameState)
            else:
                return self.max_value(gameState , agentIndex , depth)
        elif agentIndex > 0:
            return self.exp_value(gameState , agentIndex , depth)
    
    def max_value(self , gameState : GameState , agentIndex , depth):
        maxx = -1e9
        legalActions = gameState.getLegalActions(agentIndex)
        for action in legalActions:
            value = self.getValue(gameState.generateSuccessor(agentIndex , action) , (agentIndex + 1) % gameState.getNumAgents() , depth)
            if value is not None and value > maxx:
                maxx = value
        return maxx
    
    def exp_value(self , gameState : GameState , agentIndex , depth):
        total = 0
        legalActions = gameState.getLegalActions(agentIndex)
        for action in legalActions:
            value = self.getValue(gameState.generateSuccessor(agentIndex , action) , (agentIndex + 1) % gameState.getNumAgents() , depth)
            if value is not None:
                total += value
        return total / len(legalActions)
    
    def getAction(self, gameState: GameState):
        # 根节点的行动选择
        maxx = - 1e9
        best_action = None
        for action in gameState.getLegalActions(agentIndex=0):
            value = self.getValue(gameState.generateSuccessor(agentIndex=0 , action=action) , agentIndex=1 , depth=0)
            if value is not None and value > maxx:
                maxx = value
                best_action = action
        return best_action

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    Pos = currentGameState.getPacmanPosition()
    Food = currentGameState.getFood()
    GhostStates = currentGameState.getGhostStates()
    ScaredTimes = [ghostState.scaredTimer for ghostState in GhostStates]

    food_score = 0
    if len(Food.asList()) > 0:
        nearest_distance = 1e9
        for food in Food.asList():
            nearest_distance = min(nearest_distance , manhattanDistance(Pos , food))
            food_score = 9 / nearest_distance
        
    ghost_score = 0
    nearest_distance = 1e9
    for ghost in GhostStates:
        nearest_distance = min(nearest_distance , manhattanDistance(Pos , ghost.configuration.pos))
    if nearest_distance:
        ghost_score = -10 / nearest_distance

    scare_score = sum(ScaredTimes)

    return currentGameState.getScore() + food_score + ghost_score + scare_score
    

# Abbreviation
better = betterEvaluationFunction
