"Alchemist's Apprentice" by Example Author

Use scoring.
The maximum score is 25.

Table of Rankings
Score	Rank
0	"Novice"
5	"Apprentice"
15	"Journeyman"
25	"Master Alchemist"

Chapter 1 - Kinds, Values, and Variables

A lab-chamber is a kind of room.
A lab-chamber can be ventilated or smoky. A lab-chamber is usually ventilated.

A reagent is a kind of thing.
A reagent can be stabilized or volatile. A reagent is usually volatile.

Tincture is a kind of value. The tinctures are clear, amber, and violet.
A volume-unit is a kind of value. 10 ml specifies a volume-unit.

A thing has a tincture called hue.
A thing has a volume-unit called measure.

The batch heat is a number that varies. The batch heat is 2.
The guild mark is a text that varies. The guild mark is "untested".
The crucible sealed is a truth state that varies. The crucible sealed is false.

Chapter 2 - Rooms and Equipment

The Apothecary Hall is a ventilated lab-chamber. "Oak shelves gleam [if the brass burner is switched on]in warm amber firelight[otherwise]in cool daylight[end if]. [exam status]."
The Alembic Cellar is a smoky lab-chamber. "Copper coils hiss faintly along the brick wall."
The Alembic Cellar is down from the Apothecary Hall.

To say exam status:
	if the crucible sealed is true:
		say "The crucible stands sealed and ready";
	otherwise:
		say "The worktable awaits your mixture".

The brass burner is a device in the Apothecary Hall. "A polished spirit burner."
It is switched off.
The leather apron is wearable in the Apothecary Hall. "Thick tanned leather."
The brass goggles are wearable in the Apothecary Hall. "Tinted glass lenses in brass rims."
The ginger lozenge is in the Apothecary Hall. "A sharp spiced sweet."
It is edible.

The moonleaf vial is a reagent in the Apothecary Hall. "A stoppered glass vial."
The hue of the moonleaf vial is clear. The measure of the moonleaf vial is 15 ml.
The sunstone powder is a volatile reagent in the Alembic Cellar. "Fine golden dust in a tin."
The hue of the sunstone powder is amber. The measure of the sunstone powder is 20 ml.

The iron crucible is a fixed in place openable open container in the Apothecary Hall. "A blackened casting over the hearth."

Chapter 3 - Scenes

Preparation is a recurring scene.
Preparation begins when play begins.
Preparation ends happily when the score is at least 10.
Preparation ends tragically when the turn count is 12.

Distillation is a scene.
Distillation begins when Preparation ends happily.
Distillation ends happily when the crucible sealed is true and the time since Distillation began is at least 1 minute.

When Preparation begins:
	say "The Guild Examiner taps the hourglass. 'Prepare your reagents and safety gear.'".

When Preparation ends happily:
	say "The examiner nods. 'Preparation complete. Begin distillation!'".

When Preparation ends tragically:
	end the story saying "The hourglass runs out before you finish preparing.".

When Distillation begins:
	now the guild mark is "active";
	say "Blue sparks dance over the hearth as Distillation begins.".

When Distillation ends happily:
	increase the score by 10;
	now the guild mark is "certified";
	end the story finally saying "The examiner stamps your parchment with the Guild Seal!".

Chapter 4 - Custom Actions and Rules

Stabilizing is an action applying to one thing.
Understand "stabilize [reagent]" as stabilizing.

Carry out stabilizing a reagent (called the sample):
	increase the batch heat by 2;
	now the sample is stabilized;
	now the hue of the sample is violet;
	increase the score by 5;
	say "You stabilize [the sample]. Its hue shifts to [hue of the sample] at heat [batch heat].".

After wearing the leather apron:
	increase the score by 5;
	say "You tie the leather apron securely around your waist.".

After wearing the brass goggles:
	now the leather apron is worn by the player;
	say "You slip on the brass goggles and straighten your apron.".

Before eating the ginger lozenge:
	say "The sharp ginger clears your head.";
	continue the action.

After switching on the brass burner:
	increase the batch heat by 1;
	say "A steady blue flame rises from the brass burner.".

Before going to a smoky lab-chamber:
	say "Acrid vapor curls around your boots as you descend.".

Instead of examining the moonleaf vial:
	if the moonleaf vial is stabilized:
		say "The vial glows a steady [hue of the moonleaf vial] ([measure of the moonleaf vial]).";
	otherwise:
		say "The liquid swirls uneasily ([hue of the moonleaf vial], [measure of the moonleaf vial]).".

Instead of taking the sunstone powder:
	if the measure of the sunstone powder is greater than 15 ml:
		now the measure of the sunstone powder is 10 ml;
		say "You measure off a safe 10 ml portion of sunstone powder.";
	continue the action.

Sealing is an action applying to one thing.
Understand "seal [something]" as sealing.

Carry out sealing:
	if the noun is the iron crucible and the brass burner is switched on and the moonleaf vial is stabilized:
		now the crucible sealed is true;
		increase the score by 5;
		say "You clamp the lid onto the iron crucible. Heat [batch heat] holds steady ([guild mark]).";
	otherwise:
		say "You need the burner lit and the moonleaf vial stabilized before sealing the crucible.".

Instead of jumping:
	if the location is a smoky lab-chamber:
		decrease the batch heat by 1;
		end the story saying "You stumble in the smoke and shatter a flask of volatile acid!";
	otherwise:
		say "Best keep both feet on the flagstones during an exam.".

When play ends:
	if the story has ended finally:
		say "Guild Record: mark=[guild mark], heat=[batch heat].";
	otherwise:
		say "Exam Failure: mark=[guild mark], heat=[batch heat].".
