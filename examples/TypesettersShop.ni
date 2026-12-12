"Typesetter's Shop" by Example Author

Include Basic Screen Effects by Emily Short.

Include (-
Abbreviate "the " "ing " "and " "press " "brass ";
-).

Chapter 1 - State and Dynamic Text Properties

The press heat is a number that varies. The press heat is 1.
The ink level is a number that varies. The ink level is 2.
The proof printed is a truth state that varies. The proof printed is false.

The Print Shop is a room. "Shelves of lead type smell of linseed oil and café espresso. [if the press heat is greater than 1 and the ink level is greater than 1]The platen hums at heat [press heat], ready for a naïve proof.[otherwise if the press heat is greater than 1]The platen hums at heat [press heat], running low on ink.[otherwise]The iron press rests cold beside a piñata of scrap paper.[end if]"

The brass typecase is a closed openable container in the Print Shop.
The printed name of the brass typecase is "[if the press heat is greater than 1 and the ink level is greater than 1]warm inked brass typecase[otherwise if the press heat is greater than 1]warm brass typecase[otherwise]cool brass typecase[end if]".
The initial appearance of the brass typecase is "[if the brass typecase is open]An open [printed name of the brass typecase] gleams on the bench (heat [press heat]).[otherwise]A closed [printed name of the brass typecase] sits neatly beside the press.[end if]".
The description of the brass typecase is "Compartments hold über-fine sorts for résumé headers and café menus.".

The copper galley is inside the brass typecase. "A heavy tray of locked lead type reading 'Café Résumé'.".

The iron press is fixed in place in the Print Shop. "A cast-iron platen press with a long pull bar.".

Chapter 2 - Screen Effects, Optional Randomness, and Ending

Heating is an action applying to one thing.
Understand "heat [something]" as heating.

Carry out heating:
	if the noun is the iron press:
		increase the press heat by 1;
		say "You stoke the spirit lamp under the iron press. Heat rises to [press heat].";
	otherwise:
		say "No point heating [the noun].".

Wiping screen is an action applying to nothing.
Understand "wipe" as wiping screen.

Carry out wiping screen:
	clear the screen;
	say "You lay a crisp blank proof sheet on the platen.".

Pausing press is an action applying to nothing.
Understand "pause" as pausing press.

Carry out pausing press:
	say "Press any key to resume inspection...";
	wait for any key;
	say "Inspection resumed.".

Rolling die is an action applying to nothing.
Understand "roll" as rolling die.

Carry out rolling die:
	let R be a random number from 1 to 6;
	say "You toss a lead sort die and get [R]. ";
	if a random chance of 1 in 2 succeeds:
		say "[one of]Crisp impression![or]Clean kerning![at random]";
	otherwise:
		say "A faint ink smudge mars the margin.".

Proofing is an action applying to nothing.
Understand "print proof" or "proof" as proofing.

Carry out proofing:
	if the press heat is greater than 1 and the player carries the copper galley:
		now the proof printed is true;
		say "You lock the copper galley onto the platen and pull the bar. A crisp résumé proof emerges!";
		end the story finally saying "The café broadsheet goes to press on time.";
	otherwise:
		say "Heat the iron press and carry the copper galley first.".
