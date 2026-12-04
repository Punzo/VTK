## OpenXR: Bare hands on Meta Quest and Monado headsets

vtkOpenXRManager enables the `XR_EXT_hand_interaction` extension when the
runtime offers it, and the default action manifest binds its interaction
profile (`/interaction_profiles/ext/hand_interaction_ext`): the aim pose of
each hand is the hand pose and a pinch is the trigger action. On Meta Quest
headsets (and other runtimes without `XR_MSFT_hand_interaction`) the hands
now drive the scene when the controllers are put down.

`vtkOpenXRRenderWindow::GetInteractionProfileOfHand()` gives the profile the
runtime reports for each hand (also in Python), to tell bare hands from
controllers.

`vtkOpenXRRenderWindow::GetHandJoints()` gives the 26 joints of a tracked
hand (`XR_EXT_hand_tracking`, enabled when offered) in world coordinates,
with their radii: the hand trackers are created with the session.
