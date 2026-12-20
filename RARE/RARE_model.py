import numpy as np
import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package="NeuralGRASP")
class FocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss for binary classification with extreme class imbalance.

    In the CSF importance problem, only 3-5% of configurations are "important".
    Plain categorical_crossentropy leads to DEGENERATE CONVERGENCE: the model
    predicts all samples as "not important" and achieves 95-97% accuracy.

    Focal Loss fixes this by:
      FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)

    where:
      - (1 - p_t)^γ DOWN-WEIGHTS easy examples (already correctly classified)
        → forces the model to focus on the HARD minority examples
      - α_t balances the class frequency

    IMPORTANT: This is a PROPER Keras Loss subclass (not a closure), so it
    serializes correctly with model.save() / load_model() — no custom_objects
    needed at load time. The @register_keras_serializable decorator ensures
    Keras finds this class automatically when RARE_model.py is imported.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017

    Args:
        gamma: Focusing parameter. gamma=0 → standard cross-entropy.
               Higher gamma → more focus on hard examples. Typical: 2.0-5.0.
        alpha: Weight for the POSITIVE class (important CSFs).
               Typical: 0.25-0.75 for minority class.
        from_logits: If True, expects raw logits (no softmax). Default False.
    """

    def __init__(self, gamma=2.0, alpha=0.25, from_logits=False,
                 reduction=tf.keras.losses.Reduction.AUTO, name='focal_loss'):
        super().__init__(reduction=reduction, name=name)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.from_logits = bool(from_logits)

    def call(self, y_true, y_pred):
        """
        y_true: one-hot encoded, shape (batch, 2)
        y_pred: softmax probabilities (or logits if from_logits=True)
        """
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred, axis=-1)

        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)

        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)

        ce = -tf.math.log(p_t)

        focal_weight = tf.pow(1.0 - p_t, self.gamma)

        alpha_weight = (y_true[:, 1] * self.alpha +
                        (1.0 - y_true[:, 1]) * (1.0 - self.alpha))

        loss = alpha_weight * focal_weight * ce
        return tf.reduce_mean(loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            'gamma': self.gamma,
            'alpha': self.alpha,
            'from_logits': self.from_logits,
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)

@tf.keras.utils.register_keras_serializable(package="NeuralGRASP")
class CutoffRecall(tf.keras.metrics.Metric):
    """
    Recall of the PHYSICAL selection rule on REGRESSION predictions:
        predicted log10(weight) >= cutlog   AND   true log10(weight) >= cutlog
    --------------------------------------------------------------------------
    This is the metric that directly determines how much energy the selected
    CSFs capture.  Training with early stopping on val_sel_recall optimizes
    exactly the quantity that matters for the final wave function energy —
    unlike val_accuracy, which is dominated by the ~96% majority class and
    barely moves while the model learns the important tail.

    Args:
        cutlog: log10 of the physical weight cutoff (e.g. -8.6).
    """

    def __init__(self, cutlog=-8.6, name='sel_recall', **kwargs):
        super().__init__(name=name, **kwargs)
        self.cutlog = float(cutlog)
        self.tp = self.add_weight(name='tp', initializer='zeros')
        self.ap = self.add_weight(name='ap', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        if len(y_true.shape) == 2 and y_true.shape[-1] == 1:
            y_true = y_true[:, 0]
        if len(y_pred.shape) == 2 and y_pred.shape[-1] == 1:
            y_pred = y_pred[:, 0]
        true_pos = y_true >= self.cutlog
        pred_pos = y_pred >= self.cutlog
        self.tp.assign_add(tf.reduce_sum(
            tf.cast(tf.logical_and(pred_pos, true_pos), tf.float32)))
        self.ap.assign_add(tf.reduce_sum(tf.cast(true_pos, tf.float32)))

    def result(self):
        return self.tp / tf.maximum(self.ap, 1.0)

    def reset_state(self):
        self.tp.assign(0.0)
        self.ap.assign(0.0)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'cutlog': self.cutlog})
        return cfg

def build_csf_net(
    num_params,
    input_features=3,
    conv_filters=(96, 16),
    dropout=0.1,
    focal_loss_gamma=2.0,
    focal_loss_alpha=0.75,
    num_classes=2,
    learning_rate=0.001,
    task="classify",
    cutlog=-8.6,
):
    """
    The CSF importance classifier: CNN stem -> LayerNorm -> Flatten -> dense head.

    num_params is the flattened feature count (n_orbitals * input_features); the
    orbital axis is recovered as num_params // input_features, so one model
    definition serves any basis size (Re187's 64 orbitals, Pr9+'s whatever it
    is) without editing this file.

    The conv stem suppresses the fully-occupied-low / fully-vacant-high
    "background" that dominates a CSF basis, and the Flatten keeps the
    per-orbital positional structure the dense head needs (global-average
    pooling destroys it).

    Args:
        task: "classify" -> 2-way softmax over {unimportant, important};
              "regress"  -> 1 linear output predicting log10(weight).
    """
    num_orbitals = num_params // input_features

    inputs = tf.keras.layers.Input(shape=(num_orbitals, input_features),
                                   name="orbital_features")

    x = tf.keras.layers.Conv1D(conv_filters[0], 3, padding="same",
                               activation="relu", name="conv_stem1")(inputs)
    x = tf.keras.layers.Conv1D(conv_filters[1], 1, activation="relu",
                               name="conv_stem2")(x)

    x = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="final_ln")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)

    if task == "regress":
        x = tf.keras.layers.Dense(150, activation='relu', name="cls_dense1")(x)
        x = tf.keras.layers.Dropout(dropout, name="cls_drop1")(x)
        x = tf.keras.layers.Dense(120, activation='relu', name="cls_dense2")(x)
        x = tf.keras.layers.Dropout(dropout, name="cls_drop2")(x)
        x = tf.keras.layers.Dense(90, activation='relu', name="cls_dense3")(x)
        outputs = tf.keras.layers.Dense(1, name="output")(x)
        loss_fn = "mse"
        metrics = ["mae", CutoffRecall(cutlog=cutlog)]
    else:
        x = tf.keras.layers.Dense(150, activation='relu', name="cls_dense1")(x)
        x = tf.keras.layers.Dropout(dropout, name="cls_drop1")(x)
        x = tf.keras.layers.Dense(120, activation='relu', name="cls_dense2")(x)
        x = tf.keras.layers.Dropout(dropout, name="cls_drop2")(x)
        x = tf.keras.layers.Dense(90, activation='relu', name="cls_dense3")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation='softmax',
                                        name="output")(x)
        loss_fn = FocalLoss(gamma=focal_loss_gamma, alpha=focal_loss_alpha)
        metrics = ["accuracy"]

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CSF_Net")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=metrics,
    )
    return model
