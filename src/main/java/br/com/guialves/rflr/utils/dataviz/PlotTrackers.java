package br.com.guialves.rflr.utils.dataviz;

import ai.djl.ndarray.NDManager;
import lombok.ToString;
import me.tongfei.progressbar.ProgressBar;

import java.util.ArrayList;
import java.util.List;

import static br.com.guialves.rflr.djlutils.DJLMemoryManagement.managedArrayCount;

@ToString
public class PlotTrackers {

    @ToString.Exclude
    private final List<Float> episodeEpsilons;
    @ToString.Exclude
    private final List<Float> meanEpisodeRewards;
    @ToString.Exclude
    private final List<Float> meanEpisodeLoss;
    @ToString.Exclude
    private final List<Long> episodeElapsedTimes;
    private final int framesToCalcMemResources;
    private final String algorithmName;
    private int lastResourcesCount;
    private int lastResourcesCountPerEpisode;

    /**
     * The default number of frames between two counts of the managed resources.
     *
     * <p>Counting the resources walks the whole tree of managers and materializes the list of
     * every managed array: with a replay buffer of a million experiences that is more than a
     * million arrays, and the walk costs hundreds of milliseconds. It is a diagnostic, it does not
     * need to be refreshed so often.</p>
     */
    private static final int DEFAULT_FRAMES_TO_CALC_MEM_RESOURCES = 100_000;

    public PlotTrackers(String algorithmName) {
        this(DEFAULT_FRAMES_TO_CALC_MEM_RESOURCES, algorithmName);
    }

    public PlotTrackers(int framesToCalcMemResources, String algorithmName) {
        this.episodeEpsilons = new ArrayList<>();
        this.meanEpisodeRewards = new ArrayList<>();
        this.meanEpisodeLoss = new ArrayList<>();
        this.episodeElapsedTimes = new ArrayList<>();
        this.framesToCalcMemResources = framesToCalcMemResources;
        this.algorithmName = algorithmName;
    }

    public void updateTrackersMessage(ProgressBar pbar,
                                      int frames,
                                      int bufferSize,
                                      NDManager parent) {
        updateTrackersMessage(pbar, frames, bufferSize, parent, null);
    }

    public void updateTrackersMessage(ProgressBar pbar,
                                      int frames,
                                      int bufferSize,
                                      NDManager parent,
                                      NDManager parentPerEpisode) {
        if (!episodeEpsilons.isEmpty() &&
                !meanEpisodeRewards.isEmpty() &&
                !meanEpisodeLoss.isEmpty()) {

            if (frames % framesToCalcMemResources == 0) {
                lastResourcesCount = managedArrayCount(parent);
                lastResourcesCountPerEpisode = null == parentPerEpisode? 0 : managedArrayCount(parentPerEpisode);
            }

            pbar.setExtraMessage(String.format(
                    "ε=%.4f, 🪙=%.4f, 📉=%.4f, 🖼️=%d, ⏳=%d, 📥=%d, res=(all=%d, epi=%d)",
                    episodeEpsilons.getLast(),
                    meanEpisodeRewards.getLast(),
                    meanEpisodeLoss.getLast(),
                    episodeElapsedTimes.getLast(),
                    frames,
                    bufferSize,
                    lastResourcesCount,
                    lastResourcesCountPerEpisode
            ));
        }
    }

    public void showAllMetrics() {
        PlotTrackersTablesaw.showAllMetrics(episodeEpsilons, meanEpisodeRewards, meanEpisodeLoss, algorithmName);
        episodeEpsilons.clear();
        meanEpisodeRewards.clear();
        meanEpisodeLoss.clear();
    }

    public void add(float epsilon,
                    List<Double> episodeRewards,
                    float avgLoss,
                    long episodeElapsedTime) {
        float avgReward = (float) episodeRewards.stream()
                .mapToDouble(reward -> (double) reward)
                .average()
                .orElse(0.0);
        episodeEpsilons.add(epsilon);
        meanEpisodeRewards.add(avgReward);
        meanEpisodeLoss.add(avgLoss);
        episodeElapsedTimes.add(episodeElapsedTime);
    }

    public void explainTrackersMessage() {
        IO.println("ε=epsilon decay, 🪙=reward, 📉=loss, 🖼️=frames, ⏳=elapsed time, 📥=buffer size, res=alloc mem DJL");
    }
}
