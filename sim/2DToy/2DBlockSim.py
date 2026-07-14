"""
a simple 2D planar environment with domain [-1, 1], including a circle robot and an U-shape obstacle block.
This U-shape block is located at the bottom right part of the environment, and the robot is initialized at
the top left part of the environment. The robot moves with a continuous action space, but cannot collide with
the environment. Based on the penetration depth, it has an interaction force with the U-shape block. If
the interaction force is large to a certain threshold, the robot will be stopped and cannot move anymore.

The height of this U-shape block is 1, and the width is 0.5. This U-shape block has a internal gap that can be tuned
by the user so that it can result in different environment with different difficulty of collision avoidance.

The robot is a circle with a radius of 0.1, and it can move in the 2D environment with a continuous action space.

My ultimate goal is to use offline imitation, interaction imitation, and online reinforcement learning to learn a
policy that can control the robot to move from the top left part of the environment to the bottom right part of
the environment without colliding with the U-shape block. 
"""

class 2DBlockWorld():
    def __init__(self, ):
        pass

    def step(self, action):
        pass

    def reset(self):
        pass

    def render(self):
        pass

    def get_state(self):
        pass
