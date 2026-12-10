"Heist at the Museum" by Example Author

Chapter 1 - Relations, Phrases, and Arithmetic

Trusting relates various people to various people.
The verb to trust means the trusting relation.

Guarding relates one person to various things.
The verb to guard means the guarding relation.

The alarm level is a number that varies. The alarm level is -2.
The keypad unlocked is a truth state that varies. The keypad unlocked is false.

To decide whether the coast is clear:
	if the alarm level is less than 2 and the number of people in the Gallery is 1:
		decide yes;
	decide no.

To decide which number is the checksum of (N - a number):
	let R be the remainder after dividing (N * 3 + 7) by 10;
	decide on R.

To say security status for (P - a person):
	if the player trusts P:
		say "[P] nods in quiet solidarity";
	otherwise:
		say "[P] watches you with suspicion".

Chapter 2 - Geography and Characters

The Entry Corridor is a room. "Polished marble stretches toward a heavy vault door to the north. A narrow service vent looks into the Vault."
The Gallery is west of the Entry Corridor. "Velvet ropes surround display pedestals."
The Vault is a room. "Brushed steel walls surround a central plinth."

The vault door is a closed unopenable door. It is north of the Entry Corridor and south of the Vault.

The security keypad is fixed in place in the Entry Corridor. "A numeric keypad with a status LED."
The service vent is scenery in the Entry Corridor. "Slatted steel louvers offering a view into the Vault."

The accomplice is a woman in the Entry Corridor. "Elena waits near the corner, duffel bag ready."
The player trusts the accomplice.

The night guard is a man in the Gallery. "A uniformed guard making slow rounds."
The golden scarab is in the Vault. "A glittering beetle of hammered gold."
The night guard guards the golden scarab.

The ruby brooch is a thing in the Gallery. "A small velvet-mounted brooch."
The iron keycard is a thing in the Gallery. "A dull magnetic badge."
The silver keycard is a thing in the Entry Corridor. "A gleaming magnetic badge."

Chapter 3 - Scope, Disambiguation, and Grammar

After deciding the scope of the player:
	if the location is the Entry Corridor:
		place the golden scarab in scope.

Does the player mean taking the silver keycard:
	it is very likely.

Understand "kick [something]" as a mistake ("Too noisy for a museum heist.") when the alarm level is less than 5.

Punching code is an action applying to one number.
Understand "enter [number]" or "code [number]" as punching code.

Carry out punching code:
	let C be the checksum of the number understood;
	if the number understood is 41:
		now the keypad unlocked is true;
		now the vault door is open;
		say "Code accepted (checksum [C]). The vault door slides open with a soft click!";
	otherwise:
		increase the alarm level by 1;
		say "Buzz! Wrong code (checksum [C]). Alarm level is now [alarm level].".

Whispering is an action applying to one topic.
Understand "whisper [text]" as whispering.

Carry out whispering:
	if the topic understood matches "eclipse":
		say "Elena smiles. 'Right passphrase. Try code 41 on the keypad.'";
	otherwise:
		say "Elena frowns. '[one of]Not that word.[or]Try again.[or]Hint: check the sky.[stopping]'".

Chapter 4 - Persuasion, Loops, and Ending

Persuasion rule for asking the accomplice to try taking something:
	persuasion succeeds.

Persuasion rule for asking the night guard to try doing something:
	say "The night guard scowls and refuses.";
	persuasion fails.

Unsuccessful attempt by the accomplice taking something:
	say "Elena shrugs. 'I can't grab that from here.'".

Auditing is an action applying to nothing.
Understand "audit" as auditing.

Carry out auditing:
	say "Security report: [security status for the accomplice]. ";
	let count be 0;
	repeat with item running through things in the Gallery:
		increase count by 1;
	say "Items in Gallery: [count]. ";
	let step be 1;
	while step is at most 2:
		increase step by 1;
	if the coast is clear:
		say "Coast is clear for extraction.";
	otherwise:
		say "Too hot to move.".

Rule for printing a parser error when the latest parser error is the didn't understand error:
	say "Keep commands crisp—this is a heist.".

Instead of examining the golden scarab when the location is the Entry Corridor:
	say "Through the service vent slats, you spot the golden scarab gleaming on its plinth.".

After taking the golden scarab:
	try silently closing the vault door;
	say "You pocket the golden scarab and slip into the night!";
	end the story finally saying "Clean heist—zero alarms triggered.".
