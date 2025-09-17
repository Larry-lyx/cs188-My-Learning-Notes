# valueIterationAgents.py
# -----------------------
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


# valueIterationAgents.py
# -----------------------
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


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

class ValueIterationAgent(ValueEstimationAgent):
    def __init__(self, mdp: mdp.MarkovDecisionProcess, discount = 0.9, iterations = 100):
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        # 完成的是贝尔曼方程中V(s) = max_a Q(s,a)的一步
        for i in range(self.iterations):
            states = self.mdp.getStates()
            counter = util.Counter()

            for state in states:
                maxx = -1e9
                if len(self.mdp.getPossibleActions(state)) == 0:
                    maxx = 0
                else:
                    for action in self.mdp.getPossibleActions(state):
                        Q = self.computeQValueFromValues(state , action)
                        if Q > maxx:
                            maxx = Q
                counter[state] = maxx
            self.values = counter


    def getValue(self, state):
        return self.values[state]

    def computeQValueFromValues(self, state, action):
        # 完成的是贝尔曼方程中 Q(s,a) = Σ_{s'} T(s,a,s')[R(s,a,s') + γ V(s')]的一步
        # 其中的V(s')用的是当前的估值函数，即self.values
        total = 0
        for next , prob in self.mdp.getTransitionStatesAndProbs(state , action):
            total += prob * (self.mdp.getReward(state , action , next) + self.discount * self.getValue(next))
        return total

    def computeActionFromValues(self, state):
        # 根据最大Q值选出最优策略
        maxx = -1e9
        best_action = None
        for action in self.mdp.getPossibleActions(state):
            Q = self.computeQValueFromValues(state , action)
            if Q > maxx:
                maxx = Q
                best_action = action
        return best_action

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)
