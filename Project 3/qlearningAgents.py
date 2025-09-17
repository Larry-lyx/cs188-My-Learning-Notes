# qlearningAgents.py
# ------------------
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


from game import *
from learningAgents import ReinforcementAgent
from featureExtractors import *
from backend import ReplayMemory

import backend
import gridworld


import random,util,math
import numpy as np
import copy

class QLearningAgent(ReinforcementAgent):
    def __init__(self, **args):
        ReinforcementAgent.__init__(self, **args)
        self.QValues = util.Counter()

    def getQValue(self, state, action):
        # 没有计算过的Q态，返回0
        if (state , action) not in self.QValues.keys():
            return 0
        
        return self.QValues[(state , action)]

    def computeValueFromQValues(self, state):
        # 完成Q学习更新方程中求最大值的那一步
        actions = self.getLegalActions(state)
        maxx = -1e9
        # 注意对终止状态，无合法行动，要返回Q值为0
        if len(actions) == 0:
            return 0
        for action in actions:
            QValue = self.getQValue(state, action)
            if QValue > maxx:
                maxx = QValue
        return maxx

    def computeActionFromQValues(self, state):
        actions = self.getLegalActions(state)
        maxx = -1e9
        best_action = None
        for action in actions:
            QValue =  self.getQValue(state , action)
            if QValue > maxx:
                maxx = QValue
                best_action = action
        return best_action

    def getAction(self, state):
        # Pick Action
        legalActions = self.getLegalActions(state)
        action = None
        if util.flipCoin(self.epsilon):
            action = random.choice(legalActions)
        else:
            action = self.computeActionFromQValues(state)
        return action

    def update(self, state, action, nextState, reward: float):
        if nextState:
            QValue = (1 - self.alpha) * self.getQValue(state , action) + self.alpha * (reward + self.discount * self.computeValueFromQValues(nextState))
        else:
            QValue = (1 - self.alpha) * self.getQValue(state , action) + self.alpha * reward
        self.QValues[(state , action)] = QValue
    
    def getPolicy(self, state):
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        return self.computeValueFromQValues(state)


class PacmanQAgent(QLearningAgent):
    "Exactly the same as QLearningAgent, but with different default parameters"

    def __init__(self, epsilon=0.05,gamma=0.8,alpha=0.2, numTraining=0, **args):
        """
        These default parameters can be changed from the pacman.py command line.
        For example, to change the exploration rate, try:
            python pacman.py -p PacmanQLearningAgent -a epsilon=0.1
        alpha    - learning rate
        epsilon  - exploration rate
        gamma    - discount factor
        numTraining - number of training episodes, i.e. no learning after these many episodes
        """
        args['epsilon'] = epsilon
        args['gamma'] = gamma
        args['alpha'] = alpha
        args['numTraining'] = numTraining
        self.index = 0  # This is always Pacman
        QLearningAgent.__init__(self, **args)

    def getAction(self, state):
        """
        Simply calls the getAction method of QLearningAgent and then
        informs parent of action for Pacman.  Do not change or remove this
        method.
        """
        action = QLearningAgent.getAction(self,state)
        self.doAction(state,action)
        return action

class ApproximateQAgent(PacmanQAgent):
    def __init__(self, extractor='IdentityExtractor', **args):
        self.featExtractor = util.lookup(extractor, globals())()
        PacmanQAgent.__init__(self, **args)
        self.weights = util.Counter()

    def getWeights(self):
        return self.weights

    def getQValue(self, state, action):
        features = self.featExtractor.getFeatures(state , action)
        total = 0
        for item in features:
            total += features[item] * self.weights[item]
        return total

    def update(self, state, action, nextState, reward: float):
        delta = (reward + self.discount * self.getValue(nextState)) - self.getQValue(state , action)
        features = self.featExtractor.getFeatures(state , action)
        for item in features:
            self.weights[item] += self.alpha * delta * features[item]

    def final(self, state):
        """Called at the end of each game."""
        # call the super-class final method
        PacmanQAgent.final(self, state)

        # did we finish training?
        if self.episodesSoFar == self.numTraining:
            # you might want to print your weights here for debugging
            "*** YOUR CODE HERE ***"
            pass
