// Replaces a <select> inside [data-select-menu] with a themed listbox, because the
// browser's native option popup can't be styled. The <select> stays in the DOM as
// the source of truth: other scripts keep reading its value and its 'change' event.
document.addEventListener('DOMContentLoaded', function () {
    document.querySelectorAll('[data-select-menu]').forEach(enhanceSelect);

    function enhanceSelect(wrapper, index) {
        const select = wrapper.querySelector('select');
        if (!select) return;

        const listId = `select-menu-list-${index}`;
        const trigger = document.createElement('button');
        trigger.type = 'button';
        trigger.className = 'select-menu-trigger';
        trigger.setAttribute('aria-haspopup', 'listbox');
        trigger.setAttribute('aria-expanded', 'false');
        trigger.setAttribute('aria-controls', listId);
        trigger.setAttribute('aria-label', select.getAttribute('aria-label') || '');

        const triggerText = document.createElement('span');
        triggerText.className = 'select-menu-value';
        trigger.appendChild(triggerText);

        const list = document.createElement('ul');
        list.className = 'select-menu-list';
        list.id = listId;
        list.setAttribute('role', 'listbox');
        list.setAttribute('tabindex', '-1');
        list.setAttribute('aria-label', select.getAttribute('aria-label') || '');
        list.hidden = true;

        const items = Array.from(select.options).map((option, i) => {
            const item = document.createElement('li');
            item.id = `${listId}-opt-${i}`;
            item.className = 'select-menu-option';
            item.setAttribute('role', 'option');
            item.dataset.value = option.value;
            item.textContent = option.textContent;
            item.addEventListener('click', () => {
                choose(i);
                close(true);
            });
            item.addEventListener('mousemove', () => setActive(i));
            list.appendChild(item);
            return item;
        });

        select.hidden = true;
        select.tabIndex = -1;
        wrapper.append(trigger, list);

        let activeIndex = select.selectedIndex;
        syncFromSelect();

        function syncFromSelect() {
            triggerText.textContent = select.options[select.selectedIndex].textContent;
            items.forEach((item, i) => {
                item.setAttribute('aria-selected', String(i === select.selectedIndex));
            });
        }

        function setActive(i) {
            activeIndex = Math.max(0, Math.min(items.length - 1, i));
            items.forEach((item, j) => item.classList.toggle('is-active', j === activeIndex));
            list.setAttribute('aria-activedescendant', items[activeIndex].id);
            items[activeIndex].scrollIntoView({ block: 'nearest' });
        }

        function choose(i) {
            if (i === select.selectedIndex) return;
            select.selectedIndex = i;
            syncFromSelect();
            select.dispatchEvent(new Event('change', { bubbles: true }));
        }

        function open() {
            list.hidden = false;
            wrapper.classList.add('is-open');
            trigger.setAttribute('aria-expanded', 'true');
            setActive(select.selectedIndex);
            list.focus();
        }

        function close(returnFocus) {
            if (list.hidden) return;
            list.hidden = true;
            wrapper.classList.remove('is-open');
            trigger.setAttribute('aria-expanded', 'false');
            if (returnFocus) trigger.focus();
        }

        trigger.addEventListener('click', () => (list.hidden ? open() : close(true)));

        trigger.addEventListener('keydown', (e) => {
            if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(e.key)) {
                e.preventDefault();
                open();
            }
        });

        list.addEventListener('keydown', (e) => {
            switch (e.key) {
                case 'ArrowDown': e.preventDefault(); setActive(activeIndex + 1); break;
                case 'ArrowUp': e.preventDefault(); setActive(activeIndex - 1); break;
                case 'Home': e.preventDefault(); setActive(0); break;
                case 'End': e.preventDefault(); setActive(items.length - 1); break;
                case 'Enter':
                case ' ':
                    e.preventDefault();
                    choose(activeIndex);
                    close(true);
                    break;
                case 'Escape': e.preventDefault(); close(true); break;
                case 'Tab': close(false); break;
                default:
                    if (e.key.length === 1) jumpToLetter(e.key);
            }
        });

        function jumpToLetter(letter) {
            const normalize = (s) => s.normalize('NFD').replace(/[̀-ͯ()]/g, '').trim().toLowerCase();
            const target = normalize(letter);
            for (let step = 1; step <= items.length; step++) {
                const i = (activeIndex + step) % items.length;
                if (normalize(items[i].textContent).startsWith(target)) {
                    setActive(i);
                    return;
                }
            }
        }

        document.addEventListener('pointerdown', (e) => {
            if (!wrapper.contains(e.target)) close(false);
        });
    }
});
