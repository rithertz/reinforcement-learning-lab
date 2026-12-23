class SnakeRewards:

    FOOD_REWARD = 10
    DEATH_PENALTY = -10
    CLOSER_REWARD = 0.1
    FARTHER_PENALTY = -0.1
    DEFAULT_REWARD = 0

    def calculate_distance(self, head, food):

        return (
            abs(head[0] - food[0])
            + abs(head[1] - food[1])
        )

    def calculate_reward(self, old_state, new_state, done):

        if done:
            return self.DEATH_PENALTY

        if new_state["score"] > old_state["score"]:
            return self.FOOD_REWARD

        old_distance = self.calculate_distance(
            old_state["head"], old_state["food"]
        )

        new_distance = self.calculate_distance(
            new_state["head"], new_state["food"]
        )

        if new_distance < old_distance:
            return self.CLOSER_REWARD

        elif new_distance > old_distance:
            return self.FARTHER_PENALTY

        return self.DEFAULT_REWARD