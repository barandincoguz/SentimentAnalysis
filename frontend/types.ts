export interface AspectResult {
  aspect: string;
  sentiment: "positive" | "negative" | "neutral";
}

export interface ReviewResponse {
  rating: number;
  aspects: AspectResult[];
  latency_seconds: number;
  method: string;
}
