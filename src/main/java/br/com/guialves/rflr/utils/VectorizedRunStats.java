package br.com.guialves.rflr.utils;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class VectorizedRunStats {

    private final List<Double> episodeRewards;
    private final Map<Integer, Long> startEpisodeTimePerEnv;

    public VectorizedRunStats(int numberOfEnvs) {
        this.episodeRewards = new ArrayList<>(numberOfEnvs);
        this.startEpisodeTimePerEnv = new HashMap<>();
        for (int idxEnv = 0; idxEnv < numberOfEnvs; ++idxEnv) {
            episodeRewards.add(0d);
            startEpisodeTimePerEnv.put(idxEnv, System.currentTimeMillis());
        }
    }

    public void addReward(int idxEnv, double reward) {
        episodeRewards.set(idxEnv, episodeRewards.get(idxEnv) + reward);
    }

    public double getRewardThenResetIt(int idxEnv) {
        double reward = episodeRewards.get(idxEnv);
        episodeRewards.set(idxEnv, 0d);
        return reward;
    }

    public long getEpisodeElapsedTimeThenResetIt(int idxEnv) {
        long startEpisodeTime = startEpisodeTimePerEnv.get(idxEnv);
        long episodeElapsedTime = System.currentTimeMillis() - startEpisodeTime;
        startEpisodeTimePerEnv.put(idxEnv, System.currentTimeMillis());
        return episodeElapsedTime;
    }
}
