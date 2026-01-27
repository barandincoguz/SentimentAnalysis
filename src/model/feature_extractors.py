"""
Feature extraction modules for ensemble rating prediction.
Handles aspect parsing, text analysis, and quality scoring.
"""

import numpy as np
from typing import Dict, List, Any, Optional
from scipy.stats import entropy
from src.model.config import EnsembleModelConfig


class AspectParser:
    """Handle both dict and list formats from Qwen output."""

    @staticmethod
    def parse(aspects: Any) -> List[Dict[str, str]]:
        """
        Convert aspects to unified format: [{"aspect": str, "sentiment": str}, ...]

        Handles:
        - [{"aspect": "X", "sentiment": "Y"}]  (dict format)
        - [["X", "Y"], ["A", "B"]]              (list format)
        - Mixed/malformed data

        Args:
            aspects: Raw aspects data from model output

        Returns:
            List of standardized aspect dictionaries
        """
        if not aspects:
            return []

        unified = []

        for item in aspects:
            # Dict format
            if isinstance(item, dict):
                aspect = item.get('aspect', '').strip()
                sentiment = item.get('sentiment', 'neutral').strip().lower()
                if aspect:
                    unified.append({'aspect': aspect, 'sentiment': sentiment})

            # List format [aspect, sentiment]
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                aspect = str(item[0]).strip()
                sentiment = str(item[1]).strip().lower()
                if aspect:
                    unified.append({'aspect': aspect, 'sentiment': sentiment})

            # Fallback for weird formats
            elif isinstance(item, str):
                # Maybe just aspect name without sentiment
                unified.append({'aspect': item.strip(), 'sentiment': 'neutral'})

        return unified


class TextFeatureExtractor:
    """Rich text analysis - independent of aspect quality."""

    def __init__(self, config: EnsembleModelConfig):
        """
        Initialize text feature extractor.

        Args:
            config: Ensemble model configuration
        """
        self.config = config
        self.lexicon = config.features.sentiment_lexicon

        # Convert lists to sets for faster lookup
        self.strong_positive = set(self.lexicon.strong_positive)
        self.strong_negative = set(self.lexicon.strong_negative)
        self.uncertainty_markers = set(self.lexicon.uncertainty_markers)
        self.negation_words = set(self.lexicon.negation_words)
        self.contrast_words = set(self.lexicon.contrast_words)
        self.intensifiers = set(self.lexicon.intensifiers)
        self.diminishers = set(self.lexicon.diminishers)
        self.subjective_markers = set(self.lexicon.subjective_markers)
        self.extreme_words = set(self.lexicon.extreme_words)

    def extract(self, text: Optional[str]) -> Dict[str, float]:
        """
        Extract comprehensive text features.

        Args:
            text: Review text to analyze

        Returns:
            Dictionary of text features
        """
        if not text or not isinstance(text, str):
            return self._empty_features()

        text = text.strip()
        if not text:
            return self._empty_features()

        words = text.split()
        text_lower = text.lower()

        features = {}

        # --- BASIC STATS ---
        features['word_count'] = len(words)
        features['char_count'] = len(text)
        features['avg_word_len'] = np.mean([len(w) for w in words]) if words else 0
        features['unique_word_ratio'] = len(set(words)) / max(len(words), 1)

        # --- PUNCTUATION SIGNALS ---
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['exclamation_density'] = features['exclamation_count'] / max(len(words), 1)

        # Emotional punctuation (!!!, ???)
        features['multi_exclamation'] = text.count('!!') + text.count('!!!')
        features['multi_question'] = text.count('??') + text.count('???')

        # --- CAPITALIZATION (SHOUTING) ---
        features['caps_ratio'] = sum(c.isupper() for c in text) / max(len(text), 1)
        features['all_caps_words'] = sum(w.isupper() and len(w) > 2 for w in words)

        # --- SENTIMENT KEYWORDS (CRITICAL!) ---
        features['strong_pos_count'] = sum(text_lower.count(w) for w in self.strong_positive)
        features['strong_neg_count'] = sum(text_lower.count(w) for w in self.strong_negative)
        features['has_strong_pos'] = int(features['strong_pos_count'] > 0)
        features['has_strong_neg'] = int(features['strong_neg_count'] > 0)

        # Sentiment dominance
        total_strong = features['strong_pos_count'] + features['strong_neg_count']
        if total_strong > 0:
            features['strong_sentiment_net'] = (features['strong_pos_count'] - features['strong_neg_count']) / total_strong
        else:
            features['strong_sentiment_net'] = 0

        # --- NEGATION & CONTRAST ---
        features['negation_count'] = sum(text_lower.count(w) for w in self.negation_words)
        features['contrast_count'] = sum(text_lower.count(w) for w in self.contrast_words)

        # --- INTENSIFIERS & DIMINISHERS ---
        features['intensifier_count'] = sum(text_lower.count(w) for w in self.intensifiers)
        features['diminisher_count'] = sum(text_lower.count(w) for w in self.diminishers)

        # --- UNCERTAINTY ---
        features['uncertainty_count'] = sum(phrase in text_lower for phrase in self.uncertainty_markers)

        # --- READABILITY ---
        sentences = max(text.count('.') + text.count('!') + text.count('?'), 1)
        features['sentence_count'] = sentences
        features['avg_sentence_len'] = len(words) / sentences

        # --- SUBJECTIVITY ---
        features['subjectivity_markers'] = sum(phrase in text_lower for phrase in self.subjective_markers)

        # First person usage
        features['first_person_count'] = text_lower.count(' i ') + text_lower.count("i'm") + text_lower.count("i've")

        # --- EXTREME LANGUAGE ---
        features['extreme_language'] = sum(text_lower.count(w) for w in self.extreme_words)

        return features

    def _empty_features(self) -> Dict[str, float]:
        """Return zero features for missing text."""
        return {k: 0 for k in [
            'word_count', 'char_count', 'avg_word_len', 'unique_word_ratio',
            'exclamation_count', 'question_count', 'exclamation_density',
            'multi_exclamation', 'multi_question', 'caps_ratio', 'all_caps_words',
            'strong_pos_count', 'strong_neg_count', 'has_strong_pos', 'has_strong_neg',
            'strong_sentiment_net', 'negation_count', 'contrast_count',
            'intensifier_count', 'diminisher_count', 'uncertainty_count',
            'sentence_count', 'avg_sentence_len', 'subjectivity_markers',
            'first_person_count', 'extreme_language'
        ]}


class AspectQualityAnalyzer:
    """Detect low-quality aspect extractions from Qwen."""

    def __init__(self, config: EnsembleModelConfig):
        """
        Initialize aspect quality analyzer.

        Args:
            config: Ensemble model configuration
        """
        self.config = config
        self.aspect_config = config.features.aspect_quality

        # Convert to sets for faster lookup
        self.generic_aspects = set(self.aspect_config.generic_aspects)
        self.verb_aspects = set(self.aspect_config.verb_aspects)

        # Get penalty weights
        self.generic_penalty = self.aspect_config.quality_penalties.generic
        self.verb_penalty = self.aspect_config.quality_penalties.verb

    def analyze(self, aspects: List[Dict[str, str]]) -> Dict[str, float]:
        """
        Score aspect extraction quality.

        Args:
            aspects: List of aspect dictionaries

        Returns:
            Dictionary of quality metrics
        """
        if not aspects:
            return {
                'aspect_count': 0,
                'generic_ratio': 1.0,  # Assume worst case
                'verb_ratio': 0,
                'avg_aspect_len': 0,
                'aspect_diversity': 0,
                'quality_score': 0.0
            }

        aspect_names = [a['aspect'].lower().strip() for a in aspects]
        aspect_names = [a for a in aspect_names if a]

        if not aspect_names:
            return {
                'aspect_count': 0,
                'generic_ratio': 1.0,
                'verb_ratio': 0,
                'avg_aspect_len': 0,
                'aspect_diversity': 0,
                'quality_score': 0.0
            }

        generic_count = sum(1 for a in aspect_names if a in self.generic_aspects)
        verb_count = sum(1 for a in aspect_names if a in self.verb_aspects)

        # Quality score (0-1, higher is better)
        quality_score = 1.0
        quality_score -= (generic_count / len(aspect_names)) * self.generic_penalty
        quality_score -= (verb_count / len(aspect_names)) * self.verb_penalty
        quality_score *= (len(set(aspect_names)) / len(aspect_names))  # Reward diversity
        quality_score = max(0.0, min(1.0, quality_score))

        return {
            'aspect_count': len(aspect_names),
            'generic_ratio': generic_count / len(aspect_names),
            'verb_ratio': verb_count / len(aspect_names),
            'avg_aspect_len': np.mean([len(a) for a in aspect_names]),
            'aspect_diversity': len(set(aspect_names)) / len(aspect_names),
            'quality_score': quality_score
        }


class ProductionFeatureExtractor:
    """Extract all features for production use."""

    def __init__(self, config: EnsembleModelConfig):
        """
        Initialize production feature extractor.

        Args:
            config: Ensemble model configuration
        """
        self.config = config
        self.parser = AspectParser()
        self.text_extractor = TextFeatureExtractor(config)
        self.aspect_analyzer = AspectQualityAnalyzer(config)

    def extract_features(self, item: Dict[str, Any]) -> Dict[str, float]:
        """
        Extract features from Qwen output + text.

        Args:
            item: Data item containing aspects and text

        Returns:
            Dictionary of extracted features
        """
        # Parse aspects (handle both formats)
        raw_aspects = item.get('aspects', [])
        aspects = self.parser.parse(raw_aspects)

        review_text = item.get('text', '')

        # If no valid aspects, rely 100% on text
        if not aspects:
            features = {'has_aspects': 0}
            # Add aspect features as zeros
            for key in ['pos_count', 'neg_count', 'neu_count', 'total_aspects',
                       'pos_ratio', 'neg_ratio', 'net_score', 'sentiment_entropy']:
                features[f'aspect_{key}'] = 0

            # Add quality metrics as zeros
            for key in ['aspect_count', 'generic_ratio', 'verb_ratio',
                       'avg_aspect_len', 'aspect_diversity', 'quality_score']:
                features[f'quality_{key}'] = 0

        else:
            features = {'has_aspects': 1}

            # --- ASPECT SENTIMENT FEATURES ---
            pos_count = sum(1 for a in aspects if 'positive' in a['sentiment'])
            neg_count = sum(1 for a in aspects if 'negative' in a['sentiment'])
            neu_count = sum(1 for a in aspects if 'neutral' in a['sentiment'])
            total = pos_count + neg_count + neu_count

            if total == 0:
                total = 1  # Avoid division by zero

            features['aspect_pos_count'] = pos_count
            features['aspect_neg_count'] = neg_count
            features['aspect_neu_count'] = neu_count
            features['aspect_total_aspects'] = total
            features['aspect_pos_ratio'] = pos_count / total
            features['aspect_neg_ratio'] = neg_count / total
            features['aspect_net_score'] = pos_count - neg_count

            # Entropy
            probs = np.array([pos_count, neg_count, neu_count]) / total
            features['aspect_sentiment_entropy'] = entropy(probs + 1e-9)

            # --- ASPECT QUALITY ---
            quality_metrics = self.aspect_analyzer.analyze(aspects)
            for key, val in quality_metrics.items():
                features[f'quality_{key}'] = val

        # --- TEXT FEATURES (ALWAYS EXTRACTED) ---
        text_features = self.text_extractor.extract(review_text)
        for key, val in text_features.items():
            features[f'text_{key}'] = val

        # --- INTERACTION FEATURES ---
        quality_threshold = self.config.features.quality_threshold
        if features['has_aspects'] and features['quality_quality_score'] > quality_threshold:
            # If aspects are decent quality, check alignment with text
            if features['text_strong_pos_count'] + features['text_strong_neg_count'] > 0:
                text_sentiment = (features['text_strong_pos_count'] - features['text_strong_neg_count']) / \
                               (features['text_strong_pos_count'] + features['text_strong_neg_count'])
                aspect_sentiment = features['aspect_net_score'] / features['aspect_total_aspects']
                features['sentiment_alignment'] = 1 - abs(text_sentiment - aspect_sentiment)
            else:
                features['sentiment_alignment'] = 0.5
        else:
            # Poor aspects → Ignore alignment
            features['sentiment_alignment'] = 0.0

        # Confidence proxy (higher = more reliable data)
        weights = self.config.features.confidence_weights
        word_count_norm = self.config.features.text.word_count_normalize

        features['confidence'] = (
            features['quality_quality_score'] * weights.quality_score +
            min(features['text_word_count'] / word_count_norm, 1.0) * weights.text_word_count +
            features['aspect_total_aspects'] / 10 * weights.aspect_total
        )

        return features
